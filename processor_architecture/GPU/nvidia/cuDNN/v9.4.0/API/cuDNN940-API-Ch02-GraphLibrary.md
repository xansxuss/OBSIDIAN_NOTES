---
title: cuDNN 9.4.0 API Reference 02 - cudnn_graph Library（第 1/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-graph-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 2 篇：cudnn_graph Library（第 1/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 2. cudnn_graph Library（第 1/3 部分）

> 官方頁面：API Reference › cudnn_graph Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）

- Graph API（Backend descriptor）的 C 函式與型別，為新一代 cuDNN 的核心入口；對照 [[cuDNN897-API-Ch09-BackendAPI]]。


## Data Type References

These are the data type references for the cudnn_graph library.

### Struct Types

These are the struct types for the cudnn_graph library.

#### cudnnDebug_t

cudnnDebug_t is a structure used by cudnnSetCallback() and cudnnGetCallback() containing the metadata, such as time, time since start, stream ID, process and thread ID, that the user may choose to print or store in customized callbacks.

#### cudnnFraction_t

cudnnFraction_t is a structure that allows a user to define int64_t fractions.

```c
typedef struct cudnnFractionStruct {
    int64_t numerator;
    int64_t denominator;
} cudnnFraction_t;
```

### Enumeration Types

These are the enumeration types for the cudnn_graph library.

#### cudnnActivationMode_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnActivationMode_t is an enumerated type used to select the neuron activation function used in cudnnActivationForward(), cudnnActivationBackward(), and cudnnConvolutionBiasActivationForward().

Values

- **`CUDNN_ACTIVATION_SIGMOID`**：Selects the sigmoid function.
- **`CUDNN_ACTIVATION_RELU`**：Selects the rectified linear function.
- **`CUDNN_ACTIVATION_TANH`**：Selects the hyperbolic tangent function.
- **`CUDNN_ACTIVATION_CLIPPED_RELU`**：Selects the clipped rectified linear function.
- **`CUDNN_ACTIVATION_ELU`**：Selects the exponential linear function.
- **`CUDNN_ACTIVATION_IDENTITY`**：Selects the identity function, intended for bypassing the activation step in cudnnConvolutionBiasActivationForward(). (The cudnnConvolutionBiasActivationForward() function must use CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM.) Does not…
- **`CUDNN_ACTIVATION_SWISH`**：Selects the swish function.

#### cudnnBackendAttributeName_t

cudnnBackendAttributeName_t is an enumerated type that indicates the backend descriptor attributes that can be set or get using cudnnBackendSetAttribute() and cudnnBackendGetAttribute() functions. The backend descriptor to which an attribute belongs is identified by the prefix of the attribute name.

```c
typedef enum {
    CUDNN_ATTR_POINTWISE_MODE                  = 0,
    CUDNN_ATTR_POINTWISE_MATH_PREC             = 1,
    CUDNN_ATTR_POINTWISE_NAN_PROPAGATION       = 2,
    CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP       = 3,
    CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP       = 4,
    CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE = 5,
    CUDNN_ATTR_POINTWISE_ELU_ALPHA             = 6,
    CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA         = 7,
    CUDNN_ATTR_POINTWISE_SWISH_BETA            = 8,
    CUDNN_ATTR_POINTWISE_AXIS                  = 9,

    CUDNN_ATTR_CONVOLUTION_COMP_TYPE      = 100,
    CUDNN_ATTR_CONVOLUTION_CONV_MODE      = 101,
    CUDNN_ATTR_CONVOLUTION_DILATIONS      = 102,
    CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES = 103,
    CUDNN_ATTR_CONVOLUTION_POST_PADDINGS  = 104,
    CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS   = 105,
    CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS   = 106,

    CUDNN_ATTR_ENGINEHEUR_MODE            = 200,
    CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH = 201,
    CUDNN_ATTR_ENGINEHEUR_RESULTS         = 202,
    CUDNN_ATTR_ENGINEHEUR_SM_COUNT_TARGET = 203,
...
```

#### cudnnBackendAttributeType_t

The enumeration type cudnnBackendAttributeType_t specifies the data type of an attribute of a cuDNN backend descriptor. It is used to specify the type of data pointed to by the void *arrayOfElements argument of cudnnBackendSetAttribute() and cudnnBackendGetAttribute().

```c
typedef enum {
    CUDNN_TYPE_HANDLE = 0,
    CUDNN_TYPE_DATA_TYPE,
    CUDNN_TYPE_BOOLEAN,
    CUDNN_TYPE_INT64,
    CUDNN_TYPE_FLOAT,
    CUDNN_TYPE_DOUBLE,
    CUDNN_TYPE_VOID_PTR,
    CUDNN_TYPE_CONVOLUTION_MODE,
    CUDNN_TYPE_HEUR_MODE,
    CUDNN_TYPE_KNOB_TYPE,
    CUDNN_TYPE_NAN_PROPOGATION,
    CUDNN_TYPE_NUMERICAL_NOTE,
    CUDNN_TYPE_LAYOUT_TYPE,
    CUDNN_TYPE_ATTRIB_NAME,
    CUDNN_TYPE_POINTWISE_MODE,
    CUDNN_TYPE_BACKEND_DESCRIPTOR,
    CUDNN_TYPE_GENSTATS_MODE,
    CUDNN_TYPE_BN_FINALIZE_STATS_MODE,
    CUDNN_TYPE_REDUCTION_OPERATOR_TYPE,
    CUDNN_TYPE_BEHAVIOR_NOTE,
    CUDNN_TYPE_TENSOR_REORDERING_MODE,
    CUDNN_TYPE_RESAMPLE_MODE,
    CUDNN_TYPE_PADDING_MODE,
...
```

| cudnnBackendAttributeType_t | Attribute Type |
|---|---|
| CUDNN_TYPE_HANDLE | cudnnHandle_t |
| CUDNN_TYPE_DATA_TYPE | cudnnDataType_t |
| CUDNN_TYPE_BOOLEAN | bool |
| CUDNN_TYPE_INT64 | int64_t |
| CUDNN_TYPE_FLOAT | float |
| CUDNN_TYPE_DOUBLE | double |
| CUDNN_TYPE_VOID_PTR | void * |
| CUDNN_TYPE_CONVOLUTION_MODE | cudnnConvolutionMode_t |
| CUDNN_TYPE_HEUR_MODE | cudnnBackendHeurMode_t |
| CUDNN_TYPE_KNOB_TYPE | cudnnBackendKnobType_t |
| CUDNN_TYPE_NAN_PROPOGATION | cudnnNanPropagation_t |
| CUDNN_TYPE_NUMERICAL_NOTE | cudnnBackendNumericalNote_t |
| CUDNN_TYPE_LAYOUT_TYPE | cudnnBackendLayoutType_t |
| CUDNN_TYPE_ATTRIB_NAME | cudnnBackendAttributeName_t |
| CUDNN_TYPE_POINTWISE_MODE | cudnnPointwiseMode_t |
| CUDNN_TYPE_BACKEND_DESCRIPTOR | cudnnBackendDescriptor_t |
| CUDNN_TYPE_GENSTATS_MODE | cudnnGenStatsMode_t |
| CUDNN_TYPE_BN_FINALIZE_STATS_MODE | cudnnBnFinalizeStatsMode_t |
| CUDNN_TYPE_REDUCTION_OPERATOR_TYPE | cudnnReduceTensorOp_t |
| CUDNN_TYPE_BEHAVIOR_NOTE | cudnnBackendBehaviorNote_t |
| CUDNN_TYPE_TENSOR_REORDERING_MODE | cudnnBackendTensorReordering_t |
| CUDNN_TYPE_RESAMPLE_MODE | cudnnResampleMode_t |
| CUDNN_TYPE_PADDING_MODE | cudnnPaddingMode_t |
| CUDNN_TYPE_INT32 | int32_t |
| CUDNN_TYPE_CHAR | char |

（表格共 30 列，僅列前 25 列，完整請見 PDF）

#### cudnnBackendBehaviorNote_t

cudnnBackendBehaviorNote_t is an enumerated type that indicates queryable behavior notes of an engine. Users can query for an array of behavior notes from an CUDNN_BACKEND_ENGINE_DESCRIPTOR using the cudnnBackendGetAttribute() function.

```c
typedef enum {
    CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION             = 0,
    CUDNN_BEHAVIOR_NOTE_REQUIRES_FILTER_INT8x32_REORDER = 1,
    CUDNN_BEHAVIOR_NOTE_REQUIRES_BIAS_INT8x32_REORDER   = 2,
    CUDNN_BEHAVIOR_NOTE_TYPE_COUNT,
} cudnnBackendBehaviorNote_t;
```

#### cudnnBackendDescriptorType_t

cudnnBackendDescriptor_t is an enumerated type that indicates the type of backend descriptors. Users create a backend descriptor of a particular type by passing a value from this enumerate to the cudnnBackendCreateDescriptor() function.

```c
typedef enum {
    CUDNN_BACKEND_POINTWISE_DESCRIPTOR = 0,
    CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR,
    CUDNN_BACKEND_ENGINE_DESCRIPTOR,
    CUDNN_BACKEND_ENGINECFG_DESCRIPTOR,
    CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR,
    CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
    CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR,
    CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR,
    CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR,
    CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR,
    CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
    CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR,
    CUDNN_BACKEND_TENSOR_DESCRIPTOR,
    CUDNN_BACKEND_MATMUL_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR,
    CUDNN_BACKEND_REDUCTION_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR,
...
```

#### cudnnBackendHeurMode_t

cudnnBackendHeurMode_t is an enumerated type that indicates the operation mode of a CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR.

```c
typedef enum {
    CUDNN_HEUR_MODE_INSTANT  = 0,
    CUDNN_HEUR_MODE_B        = 1,
    CUDNN_HEUR_MODE_FALLBACK = 2,
    CUDNN_HEUR_MODE_A        = 3
}
```

Values

- **`CUDNN_HEUR_MODE_A and CUDNN_HEUR_MODE_INSTANT`**：CUDNN_HEUR_MODE_A provides the exact same functionality as CUDNN_HEUR_MODE_INSTANT. The purpose of this renaming is to better match the naming of CUDNN_HEUR_MODE_B. Consider the use of CUDNN_HEUR_MODE_INSTANT as deprecated; instead, use CUD…
- ConvolutionFwd
- ConvolutionBwdFilter
- ConvolutionBwdData
- ConvBNfprop
- ConvBNwgrad
- ConvBiasAct
- ConvScaleBiasAct
- DgradDreluBNBwdWeight
- patterns supported by the runtime fusion engine
- **`CUDNN_HEUR_MODE_B`**：Can utilize the neural net based heuristics to improve generalization performance compared to CUDNN_HEUR_MODE_INSTANT. In cases where the neural net is utilized, inference time on the CPU will be increased by 10-100x compared to CUDNN_HEUR_…
- 3-D convolutions
- Grouped convolutions (groupCount larger than 1)
- Dilated convolutions (any dilation for any spatial dimension larger than 1)
- **`CUDNN_HEUR_MODE_FALLBACK`**：This heuristic mode is intended to be used for finding fallback options which provide functional support (without any expectation of providing optimal GPU performance).

#### cudnnBackendKnobType_t

cudnnBackendKnobType_t is an enumerated type that indicates the type of performance knobs. Performance knobs are runtime settings to an engine that will affect its performance. Users can query for an array of performance knobs and their valid value range from a CUDNN_BACKEND_ENGINE_DESCRIPTOR using the cudnnBackendGetAttribute() function. Users can set the choice for each knob…

```c
typedef enum {
    CUDNN_KNOB_TYPE_SPLIT_K                                = 0,
    CUDNN_KNOB_TYPE_SWIZZLE                                = 1,
    CUDNN_KNOB_TYPE_TILE_SIZE                              = 2,
    CUDNN_KNOB_TYPE_USE_TEX                                = 3,
    CUDNN_KNOB_TYPE_EDGE                                   = 4,
    CUDNN_KNOB_TYPE_KBLOCK                                 = 5,
    CUDNN_KNOB_TYPE_LDGA                                   = 6,
    CUDNN_KNOB_TYPE_LDGB                                   = 7,
    CUDNN_KNOB_TYPE_CHUNK_K                                = 8,
    CUDNN_KNOB_TYPE_SPLIT_H                                = 9,
    CUDNN_KNOB_TYPE_WINO_TILE                              = 10,
    CUDNN_KNOB_TYPE_MULTIPLY                               = 11,
    CUDNN_KNOB_TYPE_SPLIT_K_BUF                            = 12,
    CUDNN_KNOB_TYPE_TILEK                                  = 13,
    CUDNN_KNOB_TYPE_STAGES                                 = 14,
    CUDNN_KNOB_TYPE_REDUCTION_MODE                         = 15,
    CUDNN_KNOB_TYPE_CTA_SPLIT_K_MODE                       = 16,
    CUDNN_KNOB_TYPE_SPLIT_K_SLC                            = 17,
    CUDNN_KNOB_TYPE_IDX_MODE                               = 18,
    CUDNN_KNOB_TYPE_SLICED                                 = 19,
    CUDNN_KNOB_TYPE_SPLIT_RS                               = 20,
    CUDNN_KNOB_TYPE_SINGLEBUFFER                           = 21,
    CUDNN_KNOB_TYPE_LDGC                                   = 22,
...
```

#### cudnnBackendLayoutType_t

cudnnBackendLayoutType_t is an enumerated type that indicates queryable layout requirements of an engine. Users can query for layout requirements from a CUDNN_BACKEND_ENGINE_DESCRIPTOR using the cudnnBackendGetAttribute() function.

```c
typedef enum {
    CUDNN_LAYOUT_TYPE_PREFERRED_NCHW   = 0,
    CUDNN_LAYOUT_TYPE_PREFERRED_NHWC   = 1,
    CUDNN_LAYOUT_TYPE_PREFERRED_PAD4CK = 2,
    CUDNN_LAYOUT_TYPE_PREFERRED_PAD8CK = 3,
    CUDNN_LAYOUT_TYPE_COUNT            = 4,
} cudnnBackendLayoutType_t;
```

#### cudnnBackendNormFwdPhase_t

cudnnBackendNormFwdPhase_t is an enumerated type used to distinguish the inference and training phase of the normalization forward operation.

```c
typedef enum {
    CUDNN_NORM_FWD_INFERENCE = 0,
    CUDNN_NORM_FWD_TRAINING  = 1,
} cudnnBackendNormFwdPhase_t;
```

#### cudnnBackendNormMode_t

cudnnBackendNormMode_t is an enumerated type to indicate the normalization mode in the backend normalization forward and normalization backward operations.

For reference:

- The definition of layer normalization can be found in the Layer Normalization paper.
- The definition of instance normalization can be found in the Instance Normalization: The Missing Ingredient for Fast Stylization paper.
- The definition of batch normalization can be found in the Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift paper.
- The definition of root mean square normalization can be found in the Root Mean Square Layer Normalization paper.
CUDNN_GROUP_NORM is not yet supported. If you try to use it, cuDNN returns a CUDNN_STATUS_INTERNAL_ERROR error.

```c
typedef enum {
    CUDNN_LAYER_NORM    = 0,
    CUDNN_INSTANCE_NORM = 1,
    CUDNN_BATCH_NORM    = 2,
    CUDNN_GROUP_NORM    = 3,
    CUDNN_RMS_NORM      = 4,
} cudnnBackendNormMode_t;
```

#### cudnnBackendNumericalNote_t

cudnnBackendNumericalNot_t is an enumerated type that indicates queryable numerical properties of an engine. Users can query for an array of numerical notes from an CUDNN_BACKEND_ENGINE_DESCRIPTOR using the cudnnBackendGetAttribute() function.

```c
typedef enum {
    CUDNN_NUMERICAL_NOTE_TENSOR_CORE = 0,
    CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS,
    CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION,
    CUDNN_NUMERICAL_NOTE_FFT,
    CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC,
    CUDNN_NUMERICAL_NOTE_WINOGRAD,
    CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_4x4,
    CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_6x6,
    CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_13x13,
    CUDNN_NUMERICAL_NOTE_STRICT_NAN_PROP,
    CUDNN_NUMERICAL_NOTE_TYPE_COUNT,
} cudnnBackendNumericalNote_t;
```

#### cudnnBackendTensorReordering_t

cudnnBackendTensorReordering_t is an enumerated type that indicates tensor reordering as a property of the tensor descriptor. Users can get and set this property in a CUDNN_BACKEND_TENSOR_DESCRIPTOR using the cudnnBackendSetAttribute() and cudnnBackendGetAttribute() functions.

```c
typedef enum {
    CUDNN_TENSOR_REORDERING_NONE    = 0,
    CUDNN_TENSOR_REORDERING_INT8x32 = 1,
    CUDNN_TENSOR_REORDERING_F16x16  = 2,
} cudnnBackendTensorReordering_t;
```

#### cudnnBnFinalizeStatsMode_t

cudnnBnFinalizeStatsMode_t is an enumerated type that that exposes the different mathematical operation modes that converts batch norm statistics and the trained scale and bias to the equivalent scale and bias to be applied in the next normalization stage for inference and training use cases.

```c
typedef enum {
    CUDNN_BN_FINALIZE_STATISTICS_TRAINING  = 0,
    CUDNN_BN_FINALIZE_STATISTICS_INFERENCE = 1,
} cudnnBnFinalizeStatsMode_t;
```

#### cudnnConvolutionMode_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnConvolutionMode_t is an enumerated type used by cudnnSetConvolution2dDescriptor() to configure a convolution descriptor. The filter used for the convolution can be applied in two different ways, corresponding mathematically to a convolution or to a cross-correlation. (A cross-correlation is equivalent to a convolution with its filter rotated by 180 degrees.)

Values

- **`CUDNN_CONVOLUTION`**：In this mode, a convolution operation will be done when applying the filter to the images.
- **`CUDNN_CROSS_CORRELATION`**：In this mode, a cross-correlation operation will be done when applying the filter to the images.

#### cudnnDataType_t

cudnnDataType_t is an enumerated type indicating the data type to which a tensor descriptor or filter descriptor refers.

Values

- **`CUDNN_DATA_FLOAT`**：The data is a 32-bit single-precision floating-point (float).
- **`CUDNN_DATA_DOUBLE`**：The data is a 64-bit double-precision floating-point (double).
- **`CUDNN_DATA_HALF`**：The data is a 16-bit floating-point.
- **`CUDNN_DATA_INT8`**：The data is an 8-bit signed integer.
- **`CUDNN_DATA_INT32`**：The data is a 32-bit signed integer.
- **`CUDNN_DATA_INT8x4`**：The data is 32-bit elements each composed of 4 8-bit signed integers. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C.
- **`CUDNN_DATA_UINT8`**：The data is an 8-bit unsigned integer.
- **`CUDNN_DATA_UINT8x4`**：The data is 32-bit elements each composed of 4 8-bit unsigned integers. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C.
- **`CUDNN_DATA_INT8x32`**：The data is 32-element vectors, each element being an 8-bit signed integer. This data type is only supported with the tensor format CUDNN_TENSOR_NCHW_VECT_C. Moreover, this data type can only be used with algo 1, meaning, CUDNN_CONVOLUTION_…
- **`CUDNN_DATA_BFLOAT16`**：The data is a 16-bit quantity, with 7 mantissa bits, 8 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_INT64`**：The data is a 64-bit signed integer.
- **`CUDNN_DATA_BOOLEAN`**：The data is a boolean (bool). Note that for type CUDNN_TYPE_BOOLEAN, elements are expected to be “packed”: that is, one byte contains 8 elements of type CUDNN_TYPE_BOOLEAN. Further, within each byte, elements are indexed from the least sign…
- **`CUDNN_DATA_FP8_E4M3`**：The data is an 8-bit quantity, with 3 mantissa bits, 4 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_FP8_E5M2`**：The data is an 8-bit quantity, with 2 mantissa bits, 5 exponent bits, and 1 sign bit.
- **`CUDNN_DATA_FAST_FLOAT_FOR_FP8`**：The data type is a higher throughput but lower precision compute type (compared to CUDNN_DATA_FLOAT) used for FP8 tensor core operations.

#### cudnnErrQueryMode_t

cudnnErrQueryMode_t is an enumerated type passed to cudnnQueryRuntimeError() to select the remote kernel error query mode.

Values

- **`CUDNN_ERRQUERY_RAWCODE`**：Read the error storage location regardless of the kernel completion status.
- **`CUDNN_ERRQUERY_NONBLOCKING`**：Report if all tasks in the user stream of the cuDNN handle were completed. If that is the case, report the remote kernel error code.
- **`CUDNN_ERRQUERY_BLOCKING`**：Wait for all tasks to complete in the user stream before reporting the remote kernel error code.

#### cudnnGenStatsMode_t

cudnnGenStatsMode_t is an enumerated type to indicate the statistics mode in the backend statistics generation operation.

Values

- **`CUDNN_GENSTATS_SUM_SQSUM`**：In this mode, the sum and sum of squares of the input tensor along the specified dimensions are computed and written out. The reduction dimensions currently supported are limited per channel, however additional support may be added upon req…

#### cudnnHandle_t

cudnnHandle_t is a pointer to an opaque structure holding the cuDNN library context. The cuDNN library context must be created using cudnnCreate() and the returned handle must be passed to all subsequent library function calls. The context should be destroyed at the end using cudnnDestroy(). The context is associated with only one GPU device, the current device at the time of t…

#### cudnnMathType_t

cudnnMathType_t is an enumerated type used to indicate if the use of Tensor Core operations is permitted in a given library routine.

Values

- **`CUDNN_DEFAULT_MATH`**：Tensor Core operations are not used on pre-NVIDIA A100 GPU devices. On A100 GPU architecture devices, Tensor Core TF32 operation is permitted.
- **`CUDNN_TENSOR_OP_MATH`**：The use of Tensor Core operations is permitted but will not actively perform datatype down conversion on tensors in order to utilize Tensor Cores.
- **`CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION`**：The use of Tensor Core operations is permitted and will actively perform datatype down conversion on tensors in order to utilize Tensor Cores.
- **`CUDNN_FMA_MATH`**：Restricted to only kernels that use FMA instructions. On pre-NVIDIA A100 GPU devices, CUDNN_DEFAULT_MATH and CUDNN_FMA_MATH have the same behavior: Tensor Core kernels will not be selected. With NVIDIA Ampere architecture and CUDA toolkit 1…

#### cudnnNanPropagation_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnNanPropagation_t is an enumerated type used to indicate if a given routine should propagate Nan numbers. This enumerated type is used as a field for the cudnnActivationDescriptor_t descriptor and cudnnPoolingDescriptor_t descriptor.

Values

- **`CUDNN_NOT_PROPAGATE_NAN`**：NAN numbers are not propagated.
- **`CUDNN_PROPAGATE_NAN`**：NAN numbers are propagated.

#### cudnnCTCGradMode_t

Enumerated type used by cudnnSetCTCLossDescriptor_v9 and cudnnGetCTCLossDescriptor_v9 to indicate the behavior for out of boundary (OOB) samples. OOB samples are samples where L+R > T is encountered during the gradient calculation.

- If ctcGradMode is set to CUDNN_CTC_SKIP_OOB_GRADIENTS, then the CTC loss function does not write to the gradient buffer for that sample. Instead, the current values, even not finite, are retained.
- If ctcGradMode is set to CUDNN_CTC_ZERO_OOB_GRADIENTS, then the gradient for that sample is set to zero. This guarantees a finite gradient.

#### cudnnPaddingMode_t

cudnnPaddingMode_t is an enumerated type to indicate the padding mode in the backend resample operations.

```c
typedef enum {
    CUDNN_ZERO_PAD     = 0,
    CUDNN_NEG_INF_PAD  = 1,
    CUDNN_EDGE_VAL_PAD = 2,
} cudnnPaddingMode_t;
```

#### cudnnPointwiseMode_t

cudnnPointwiseMode_t is an enumerated type to indicate the intended pointwise math operation in the backend pointwise operation descriptor.

Values

- **`CUDNN_POINTWISE_ADD`**：A pointwise addition between two tensors is computed.
- **`CUDNN_POINTWISE_ADD_SQUARE`**：A pointwise addition between the first tensor and the square of the second tensor is computed.
- **`CUDNN_POINTWISE_DIV`**：A pointwise true division of the first tensor by second tensor is computed.
- **`CUDNN_POINTWISE_MAX`**：A pointwise maximum is taken between two tensors.
- **`CUDNN_POINTWISE_MIN`**：A pointwise minimum is taken between two tensors.
- **`CUDNN_POINTWISE_MOD`**：A pointwise floating-point remainder of the first tensor’s division by the second tensor is computed.
- **`CUDNN_POINTWISE_MUL`**：A pointwise multiplication between two tensors is computed.
- **`CUDNN_POINTWISE_POW`**：A pointwise value from the first tensor to the power of the second tensor is computed.
- **`CUDNN_POINTWISE_SUB`**：A pointwise subtraction between two tensors is computed.
- **`CUDNN_POINTWISE_ABS`**：A pointwise absolute value of the input tensor is computed.
- **`CUDNN_POINTWISE_CEIL`**：A pointwise ceiling of the input tensor is computed.
- **`CUDNN_POINTWISE_COS`**：A pointwise trigonometric cosine of the input tensor is computed.
- **`CUDNN_POINTWISE_EXP`**：A pointwise exponential of the input tensor is computed.
- **`CUDNN_POINTWISE_FLOOR`**：A pointwise floor of the input tensor is computed.
- **`CUDNN_POINTWISE_LOG`**：A pointwise natural logarithm of the input tensor is computed.
- **`CUDNN_POINTWISE_NEG`**：A pointwise numerical negative of the input tensor is computed.
- **`CUDNN_POINTWISE_RSQRT`**：A pointwise reciprocal of the square root of the input tensor is computed.
- **`CUDNN_POINTWISE_SIN`**：A pointwise trigonometric sine of the input tensor is computed.
- **`CUDNN_POINTWISE_SQRT`**：A pointwise square root of the input tensor is computed.
- **`CUDNN_POINTWISE_TAN`**：A pointwise trigonometric tangent of the input tensor is computed.
- **`CUDNN_POINTWISE_ERF`**：A pointwise Error Function is computed.
- **`CUDNN_POINTWISE_IDENTITY`**：No computation is performed. As with other pointwise modes, this mode provides implicit conversions by specifying the data type of the input tensor as one type, and the data type of the output tensor as another.
- **`CUDNN_POINTWISE_RELU_FWD`**：A pointwise rectified linear activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_TANH_FWD`**：A pointwise tanh activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SIGMOID_FWD`**：A pointwise sigmoid activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_ELU_FWD`**：A pointwise Exponential Linear Unit activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_FWD`**：A pointwise Gaussian Error Linear Unit activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SOFTPLUS_FWD`**：A pointwise softplus activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SWISH_FWD`**：A pointwise swish activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_APPROX_TANH_FWD`**：A pointwise tanh approximation of the Gaussian Error Linear Unit activation function of the input tensor is computed. The tanh GELU approximation is computed as \(0.5x\left( 1+\tanh\left[ \sqrt{2/\pi}\left( x+0.044715x^{3} \right) \right] \…
- **`CUDNN_POINTWISE_RELU_BWD`**：A pointwise first derivative of rectified linear activation of the input tensor is computed.
- **`CUDNN_POINTWISE_TANH_BWD`**：A pointwise first derivative of tanh activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SIGMOID_BWD`**：A pointwise first derivative of sigmoid activation of the input tensor is computed.
- **`CUDNN_POINTWISE_ELU_BWD`**：A pointwise first derivative of Exponential Linear Unit activation of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_BWD`**：A pointwise first derivative of Gaussian Error Linear Unit activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SOFTPLUS_BWD`**：A pointwise first derivative of softplus activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SWISH_BWD`**：A pointwise first derivative of swish activation of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_APPROX_TANH_BWD`**：A pointwise first derivative of the tanh approximation of the Gaussian Error Linear Unit activation of the input tensor is computed. This is computed as \(0.5\left( 1+\tanh\left( b\left( x+cx^{3} \right) \right)+bxsech^{2}\left( b\left( cx^…
- **`CUDNN_POINTWISE_CMP_EQ`**：A pointwise truth value of the first tensor equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_NEQ`**：A pointwise truth value of the first tensor not equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_GT`**：A pointwise truth value of the first tensor greater than the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_GE`**：A pointwise truth value of the first tensor greater than equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_LT`**：A pointwise truth value of the first tensor less than the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_LE`**：A pointwise truth value of the first tensor less than equal to the second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_AND`**：A pointwise truth value of the first tensor logical AND second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_OR`**：A pointwise truth value of the first tensor logical OR second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_NOT`**：A pointwise truth value of input tensors logical NOT is computed.
- **`CUDNN_POINTWISE_GEN_INDEX`**：A pointwise index value of the input tensor is generated along a given axis.
- **`CUDNN_POINTWISE_BINARY_SELECT`**：A pointwise value is selected amongst two input tensors based on a given predicate tensor.
- **`CUDNN_POINTWISE_RECIPROCAL`**：A pointwise reciprocal of the input tensor is computed. In other words, for every element x in the input tensor, 1/x is computed.

#### cudnnReduceTensorOp_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnReduceTensorOp_t is an enumerated type used to indicate the Tensor Core operation to be used by the cudnnReduceTensor() routine. This enumerated type is used as a field for the cudnnReduceTensorDescriptor_t descriptor.

Values

- **`CUDNN_REDUCE_TENSOR_ADD`**：The operation to be performed is addition.
- **`CUDNN_REDUCE_TENSOR_MUL`**：The operation to be performed is multiplication.
- **`CUDNN_REDUCE_TENSOR_MIN`**：The operation to be performed is a minimum comparison.
- **`CUDNN_REDUCE_TENSOR_MAX`**：The operation to be performed is a maximum comparison.
- **`CUDNN_REDUCE_TENSOR_AMAX`**：The operation to be performed is a maximum comparison of absolute values.
- **`CUDNN_REDUCE_TENSOR_AVG`**：The operation to be performed is averaging.
- **`CUDNN_REDUCE_TENSOR_NORM1`**：The operation to be performed is addition of absolute values.
- **`CUDNN_REDUCE_TENSOR_NORM2`**：The operation to be performed is a square root of the sum of squares.
- **`CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS`**：The operation to be performed is multiplication, not including elements of value zero.

#### cudnnReorderType_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnReorderType_t is an enumerated type to set the convolution reordering type. The reordering type can be set by cudnnSetConvolutionReorderType() and its status can be read by cudnnGetConvolutionReorderType().

```c
typedef enum {
    CUDNN_DEFAULT_REORDER = 0,
    CUDNN_NO_REORDER      = 1,
    } cudnnReorderType_t;
```

#### cudnnResampleMode_t

cudnnResampleMode_t is an enumerated type to indicate the resample mode in the backend resample operations.

```c
typedef enum {
    CUDNN_RESAMPLE_NEAREST                 = 0,
    CUDNN_RESAMPLE_BILINEAR                = 1,
    CUDNN_RESAMPLE_AVGPOOL                 = 2,
    CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING = 2,
    CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING = 4,
    CUDNN_RESAMPLE_MAXPOOL                 = 3,
} cudnnResampleMode_t;
```

#### cudnnRngDistribution_t

cudnnRngDistribution_t is an enumerated type to indicate the distribution to be used in the backend Rng (random number generator) operation.

```c
typedef enum {
    CUDNN_RNG_DISTRIBUTION_BERNOULLI,
    CUDNN_RNG_DISTRIBUTION_UNIFORM,
    CUDNN_RNG_DISTRIBUTION_NORMAL,
} cudnnRngDistribution_t;
```

Values

- **`CUDNN_RNG_DISTRIBUTION_BERNOULLI`**：The bernoulli distribution is used for the random number generation. The attribute CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY can be used to specify the probability of generating 1’s.
- **`CUDNN_RNG_DISTRIBUTION_UNIFORM`**：The uniform distribution is used for the random number generation. The attribute CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM and CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM can be used to specify the minimum and maximum value between which the random numbe…
- **`CUDNN_RNG_DISTRIBUTION_NORMAL`**：The normal distribution is used for the random number generation. The attribute CUDNN_ATTR_RNG_NORMAL_DIST_MEAN and CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION can be used to specify the mean and standard deviation of the random number ge…

#### cudnnSeverity_t

cudnnSeverity_t is an enumerated type passed to the customized callback function for logging that users may set. This enumerate describes the severity level of the item, so the customized logging call back may react differently. The numerical values are the same that are to be used for setting the CUDNN_LOGLEVEL_DBG environment variable.

Values

- **`CUDNN_SEV_FATAL = 0`**：This value indicates a fatal error emitted by cuDNN.
- **`CUDNN_SEV_ERROR = 1`**：This value indicates a normal error emitted by cuDNN.
- **`CUDNN_SEV_WARNING = 2`**：This value indicates a warning emitted by cuDNN.
- **`CUDNN_SEV_INFO = 3`**：This value indicates a piece of information (for example, API log) emitted by cuDNN.

#### cudnnSignalMode_t

cudnnSignalMode_t is an enumerated type to indicate the signaling mode in the backend signal operation.

```c
typedef enum {
    CUDNN_SIGNAL_SET  = 0,
    CUDNN_SIGNAL_WAIT = 1,
} cudnnSignalMode_t;
```

Values

- **`CUDNN_SIGNAL_SET`**：The flag variable is updated with the provided signal value atomically.
- **`CUDNN_SIGNAL_WAIT`**：The operation blocks until the flag variable keeps comparing equal to the provided signal value.

#### cudnnStatus_t

cudnnStatus_t is an enumerated type used for function status returns. All cuDNN library functions return their status, which can be one of the following values:

Values

- **`CUDNN_STATUS_SUCCESS`**：The operation was completed successfully.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The cuDNN library was not initialized properly. This error is usually returned when a call to cudnnCreate() fails or when cudnnCreate() has not been called prior to calling another cuDNN routine. In the former case, it is usually due to an…
- **`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`**：Some cuDNN sub libraries have different versions, indicative of an installation issue.
- **`CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH`**：The schema used for serialization is not what the current cuDNN library expects, thus the serialized artifact is no longer valid and needs to be re-serialized.
- **`CUDNN_STATUS_DEPRECATED`**：This error code may be reported in the warning logging level as a reminder that some functionality is under deprecation and will be removed in the next major version update.
- **`CUDNN_STATUS_LICENSE_ERROR`**：The functionality requested requires some license and an error was detected when trying to check the current licensing. This error can happen if the license is not present or is expired or if the environment variable NVIDIA_LICENSE_FILE is…
- **`CUDNN_STATUS_RUNTIME_IN_PROGRESS`**：Some tasks in the user stream are not completed.
- **`CUDNN_STATUS_RUNTIME_FP_OVERFLOW`**：Numerical overflow occurred during the GPU kernel execution.
- **`CUDNN_STATUS_BAD_PARAM`**：This is an error category code. An incorrect value or parameter was passed to the function.
- **`CUDNN_STATUS_BAD_PARAM_NULL_POINTER`**：The cuDNN API has unexpectedly received a null pointer from the user.
- **`CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER`**：The cuDNN API has received a misaligned pointer from the user.
- **`CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED`**：The backend descriptor has not been finalized.
- **`CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND`**：The cuDNN API has received an out-of-bound value.
- **`CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT`**：The cuDNN API has received a memory buffer with insufficient space.
- **`CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH`**：The cuDNN API has received an unexpected stream.
- **`CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH`**：The cuDNN API has received inconsistent tensor shapes.
- **`CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES`**：The cuDNN API has received duplicated entries.
- **`CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE`**：The cuDNN API has received an invalid or unsupported attribute type.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：This is an error category code. The functionality requested is not currently supported by cuDNN.
- **`CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN`**：cuDNN does not currently support such an operation graph pattern.
- **`CUDNN_STATUS_NOT_SUPPORTED_SHAPE`**：cuDNN does not currently support the tensor shapes used in some specific operation or graph pattern.
- **`CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE`**：cuDNN does not currently support the tensor data type.
- **`CUDNN_STATUS_NOT_SUPPORTED_LAYOUT`**：cuDNN does not currently support the tensor layout.
- **`CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER`**：The requested functionality is not compatible with the current CUDA driver.
- **`CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART`**：The requested functionality is not compatible with the current CUDA runtime.
- **`CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH`**：The function requires a feature absent from the current GPU device.
- **`CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING`**：A runtime library required by cuDNN cannot be found in the predefined search paths. These libraries are libcuda.so (nvcuda.dll) and libnvrtc.so (nvrtc64_<Major Release Version><Minor Release Version>_0.dll and nvrtc-builtins64_<Major Releas…
- **`CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE`**：The requested functionality is not available due to missing a sublibrary.
- **`CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT`**：The requested functionality is not available due to the insufficient shared memory size on the GPU.
- **`CUDNN_STATUS_NOT_SUPPORTED_PADDING`**：The requested functionality is not available due to padding requirements.
- **`CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM`**：The requested functionality is not available because they lead to invalid kernel launch parameters.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：This is an error category code. An internal cuDNN operation failed.
- **`CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED`**：A runtime kernel has failed to be compiled.
- **`CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE`**：An unexpected internal inconsistency has been detected.
- **`CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED`**：An internal host memory allocation failed inside the cuDNN library.
- **`CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED`**：Resource allocation failed inside the cuDNN library.
- **`CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM`**：Invalid kernel launch parameters are unexpectedly detected.
- **`CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED`**：Access to GPU memory space failed, which is usually caused by a failure to bind a texture. To correct, prior to the function call, unbind any previously bound textures. Otherwise, this may indicate an internal error/bug in the library.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：This is an error category code. The GPU program failed to execute. This is usually caused by a failure to launch a kernel on the GPU, which can be caused by another library that cuDNN depends on.
- **`CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER`**：The GPU program failed to execute due to an error reported by the CUDA driver.
- **`CUDNN_STATUS_EXECUTION_FAILED_CUBLAS`**：The GPU program failed to execute due to an error reported by cuBLAS.
- **`CUDNN_STATUS_EXECUTION_FAILED_CUDART`**：The GPU program failed to execute due to an error reported by the CUDA runtime.
- **`CUDNN_STATUS_EXECUTION_FAILED_CURAND`**：The GPU program failed to execute due to an error reported by cuRAND.
Additionally, the following macros can be used on cudnnStatus_t error codes.

- **`CUDNN_STATUS_CATEGORY(full_error_code)`**：Extract the category error code from a cudnnStatus_t error code full_error_code. This is useful for checking if an error belongs to a certain category. For example, CUDNN_STATUS_CATEGORY(CUDNN_STATUS_BAD_PARAM_NULL_POINTER) will output CUDN…
- **`CUDNN_STATUS_SPECIFIC_ERROR(full_error_code)`**：Extract the specific error code from a cudnnStatus_t error code full_error_code, that is, removing the category.
- **`CUDNN_STATUS_FULL_ERROR_CODE(category, specific_err)`**：Recombine a category error code and a specific code in the same category into a full cudnnStatus_t error code, such that CUDNN_STATUS_FULL_ERROR_CODE(CUDNN_STATUS_CATEGORY(e), CUDNN_STATUS_SPECIFIC_ERROR(e)) == e, for any valid cudnnStatus_…

#### cudnnTensorFormat_t

cudnnTensorFormat_t is an enumerated type used by cudnnSetTensor4dDescriptor() to create a tensor with a pre-defined layout. For a detailed explanation of how these tensors are arranged in memory, refer to Data Layout Formats.

Values

- **`CUDNN_TENSOR_NCHW`**：This tensor format specifies that the data is laid out in the following order: batch size, feature maps, rows, columns. The strides are implicitly defined in such a way that the data are contiguous in memory with no padding between images,…
- **`CUDNN_TENSOR_NHWC`**：This tensor format specifies that the data is laid out in the following order: batch size, rows, columns, feature maps. The strides are implicitly defined in such a way that the data are contiguous in memory with no padding between images,…
- **`CUDNN_TENSOR_NCHW_VECT_C`**：This tensor format specifies that the data is laid out in the following order: batch size, feature maps, rows, columns. However, each element of the tensor is a vector of multiple feature maps. The length of the vector is carried by the dat…

### Uncategorized

These are the uncategorized references found in the cudnn_graph library.

#### cudnnBackendDescriptor_t

cudnnBackendDescriptor_t is a typedef void pointer to one of many opaque descriptor structures. The type of structure that it points to is determined by the argument when allocating the memory for the opaque structure using cudnnBackendCreateDescriptor().

Attributes of a descriptor can be set using cudnnBackendSetAttribute(). After all required attributes of a descriptor are set, the descriptor can be finalized by cudnnBackendFinalize(). From a finalized descriptor, one can query its queryable attributes using cudnnBackendGetAttribute(). Finally, the memory allocated for a descriptor can be freed using cudnnBackendDestroyDescrip…

## API Functions

These are the API functions in the cudnn_graph library.

### cudnnBackendCreateDescriptor()

This function allocates memory in the descriptor for a given descriptor type and at the location pointed by the descriptor.

```c
cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t descriptorType, cudnnBackendDescriptor_t *descriptor)
```

Note

The cudnnBackendDescriptor_t is a pointer to void *.

Parameters

- **`descriptorType`**：Input. One among the enumerated cudnnBackendDescriptorType_t.
- **`descriptor`**：Input. Pointer to an instance of cudnnBackendDescriptor_t to be created.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The creation was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Creating a descriptor of a given type is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.

### cudnnBackendDestroyDescriptor()

This function destroys instances of cudnnBackendDescriptor_t that were previously created using cudnnBackendCreateDescriptor().

```c
cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_tdescriptor)
```

Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t previously created by cudnnBackendCreateDescriptor().
Returns

- **`CUDNN_STATUS_SUCCESS`**：The memory was destroyed successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The destruction of memory failed.
- **`Undefined Behavior`**：The descriptor was altered between the Create and Destroy Descriptor.
- **`Undefined`**：The value pointed by the descriptor will be Undefined after the memory is free and done.

### cudnnBackendExecute()

This function executes the given Engine Configuration Plan on the VariantPack and the finalized ExecutionPlan on the data. The data and the working space are encapsulated in the VariantPack.

```c
cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t varianPack)
```

Parameters

- **`executionPlan`**：Input. Pointer to the finalized ExecutionPlan.
- **`variantPack`**：Input. Pointer to the finalized VariantPack consisting of: Data pointer for each non-virtual pointer of the operation set in the execution plan. Pointer to user-allocated workspace in global memory at least as large as the size queried from…
- Data pointer for each non-virtual pointer of the operation set in the execution plan.
- Pointer to user-allocated workspace in global memory at least as large as the size queried from CUDNN_BACKEND_.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The ExecutionPlan was executed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An incorrect or inconsistent value is encountered. For example, a required data pointer is invalid.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Some internal errors were encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：An error was encountered executing the plan with the variant pack.

### cudnnBackendFinalize()

This function finalizes the memory pointed to by the descriptor. The type of finalization is done depending on the descriptorType argument with which the descriptor was created using cudnnBackendCreateDescriptor() or initialized using cudnnBackendInitialize().

```c
cudnnStatus_t cudnnbBackendFinalize(cudnnBackendDescriptor descriptor)
```

cudnnBackendFinalize() also checks all the attributes set between the create/initialization and finalize phase. If successful, cudnnBackendFinalize() returns CUDNN_STATUS_SUCCESS and the finalized state of the descriptor is set to true. In this state, setting attributes using cudnnBackendSetAttribute() is not allowed. Getting attributes using cudnnBackendGetAttribute() is only…

Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t to finalize.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_BAD_PARAMS`**：Invalid descriptor attribute values or combination thereof is encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Descriptor attribute values or combinations therefore not supported by the current version of cuDNN are encountered.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Some internal errors are encountered.

### cudnnBackendGetAttribute()

This function retrieves the values of an attribute of a descriptor. attributeName is the name of the attribute whose value is requested. attributeType is the type of attribute. requestsedElementCount is the number of elements to be potentially retrieved. The number of elements for the requested attribute is stored in elementCount. The retrieved values are stored in arrayOfEleme…

```c
cudnnStatus_t cudnnBackendGetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t requestedElementCount,
    int64_t *elementCount,
    void *arrayOfElements);
```

Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t whose attribute the user wants to retrieve.
- **`attributeName`**：Input. The name of the attribute being get from the on the descriptor.
- **`attributeType`**：Input. The type of attribute.
- **`requestedElementCount`**：Input. Number of elements to output to arrayOfElements.
- **`elementCount`**：Input. Output pointer for the number of elements the descriptor attribute has. Note that cudnnBackendGetAttribute() will only write the least of this and requestedElementCount elements to arrayOfElements.
- **`arrayOfElements`**：Input. Array of elements of the datatype of the attributeType. The data type of the attributeType is listed in the mapping table of cudnnBackendAttributeType_t.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The attributeName was given to the descriptor successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：One or more invalid or inconsistent argument values were encountered. Some examples include: attributeName is not a valid attribute for the descriptor. attributeType is not one of the valid types for the attribute.
- attributeName is not a valid attribute for the descriptor.
- attributeType is not one of the valid types for the attribute.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The descriptor has not been successfully finalized using cudnnBackendFinalize().

### cudnnBackendInitialize()

This function has been deprecated in cuDNN 9.2.

This function repurposes a pre-allocated memory pointed to by a descriptor of size sizeInByte to a backend descriptor of type descriptorType. The finalized state of the descriptor is set to false.

```c
cudnnStatus_t cudnnBackendInitialize(cudnnBackendDescriptor_t descriptor, cudnnBackendDescriptorType_t descriptorType, size_t sizeInBytes)
```

Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t to be initialized.
- **`descriptorType`**：Input. Enumerated value for the type of cuDNN backend descriptor.
- **`sizeInBytes`**：Input. Size of memory pointed to by descriptor.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The memory was initialized successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or inconsistent argument value is encountered. Some examples include: descriptor is a nullptr sizeInBytes is less than the size required by the descriptor type
- descriptor is a nullptr
- sizeInBytes is less than the size required by the descriptor type

### cudnnBackendSetAttribute()

This function sets an attribute of a descriptor to values provided as a pointer. descriptor is the descriptor to be set. attributeName is the name of the attribute to be set. attributeType is the type of attribute. The value to which the attribute is set, is pointed by the arrayOfElements. The number of elements is given by elementCount. This function will return CUDNN_STATUS_N…

```c
cudnnStatus_t cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t elementCount,
    void *arrayOfElements);
```

Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t whose attribute is being set.
- **`attributeName`**：Input. The name of the attribute being set on the descriptor.
- **`attributeType`**：Input. The type of attribute.
- **`elementCount`**：Input. Number of elements being set.
- **`arrayOfElements`**：Input. The starting location for an array from where to read the values from. The elements of the array are expected to be of the datatype of the attributeType. The datatype of the attributeType is listed in the mapping table of cudnnBacken…
Returns

- **`CUDNN_STATUS_SUCCESS`**：The attributeName was set to the descriptor.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The backend descriptor pointed to by the descriptor is already in the finalized state.
- **`CUDNN_STATUS_BAD_PARAM`**：The function is called with arguments that correspond to invalid values. Some examples include: attributeName is not a settable attribute of descriptor. attributeType is incorrect for this attributeName. elemCount value is unexpected. array…
- attributeName is not a settable attribute of descriptor.
- attributeType is incorrect for this attributeName.
- elemCount value is unexpected.
- arrayOfElements contains values invalid for the attributeType.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The values to which the attributes are being set are not supported by the current version of cuDNN.

### cudnnCreate()

This function initializes the cuDNN library and creates a handle to an opaque structure holding the cuDNN library context. It allocates hardware resources on the host and device and must be called prior to making any other cuDNN library calls.

```c
cudnnStatus_t cudnnCreate(cudnnHandle_t *handle)
```

The cuDNN library handle is tied to the current CUDA device (context). To use the library on multiple devices, one cuDNN handle needs to be created for each device.

For a given device, multiple cuDNN handles with different configurations (for example, different current CUDA streams) may be created. Because cudnnCreate() allocates some internal resources, the release of those resources by calling cudnnDestroy() will implicitly call cudaDeviceSynchronize; therefore, the recommended best practice is to call cudnnCreate() or cudnnDestroy() out…

For multithreaded applications that use the same device from different threads, the recommended programming model is to create one (or a few, as is convenient) cuDNN handles per thread and use that cuDNN handle for the entire life of the thread.

Parameters

- **`handle`**：Output. Pointer to pointer where to store the address to the allocated cuDNN handle. For more information, refer to cudnnHandle_t.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) input pointer supplied.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：No compatible GPU found, CUDA driver not installed or disabled, CUDA runtime API initialization failed.
- **`CUDNN_STATUS_ARCH_MISMATCH`**：NVIDIA GPU architecture is too old.
- **`CUDNN_STATUS_ALLOC_FAILED`**：Host memory allocation failed.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：CUDA resource allocation failed.
- **`CUDNN_STATUS_LICENSE_ERROR`**：cuDNN license validation failed (only when the feature is enabled).
- **`CUDNN_STATUS_SUCCESS`**：cuDNN handle was created successfully.

### cudnnDestroy()

This function releases the resources used by the cuDNN handle. This function is usually the last call made to cuDNN with a particular handle. Because cudnnCreate() allocates internal resources, the release of those resources by calling cudnnDestroy() will implicitly call cudaDeviceSynchronize; therefore, the recommended best practice is to call cudnnCreate() or cudnnDestroy() o…

```c
cudnnStatus_t cudnnDestroy(cudnnHandle_t handle)
```

Parameters

- **`handle`**：Input. The cuDNN handle to be destroyed.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The cuDNN context destruction was successful.

### cudnnGetCallback()

This function queries the internal states of cuDNN error reporting functionality.

```c
cudnnStatus_t cudnnGetCallback(
        unsigned            mask,
        void                **udata,
        cudnnCallback_t     fptr)
```

Parameters

- **`mask`**：Output. Pointer to the address where the current internal error reporting message bit mask will be outputted.
- **`udata`**：Output. Pointer to the address where the current internally stored udata address will be stored.
- **`fptr`**：Output. Pointer to the address where the current internally stored callback function pointer will be stored. When the built-in default callback function is used, NULL will be outputted.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The function launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If any of the input parameters are NULL.

### cudnnGetCudartVersion()

The same version of a given cuDNN library can be compiled against different CUDA toolkit versions. This routine returns the CUDA toolkit version that the currently used cuDNN library has been compiled against.

```c
size_t cudnnGetCudartVersion()
```

### cudnnGetErrorString()

This function converts the cuDNN status code to a NULL terminated (ASCIIZ) static string. For example, when the input argument is CUDNN_STATUS_SUCCESS, the returned string is CUDNN_STATUS_SUCCESS. When an invalid status value is passed to the function, the returned string is CUDNN_UNKNOWN_STATUS.

```c
const char * cudnnGetErrorString(cudnnStatus_t status)
```

Parameters

- **`status`**：Input. cuDNN enumerant status code.
Returns

Pointer to a static, NULL terminated string with the status name.

### cudnnGetLastErrorString()

This function retrieves the last encountered cuDNN error message in the current thread to a NULL terminated (ASCIIZ) string. Inside the cuDNN library, the messages are stored in thread local buffers. The error is cleared after the user calls this API to retrieve it.

```c
void cudnnGetLastErrorString(char *message, size_t max_size);
```

Parameters

- **`message`**：Output. Pointer to a character buffer that can store the error message. As we do not manage the thread-safety of the pre-allocated output buffer “message” to avoid unnecessary overhead, we ask that the user ensure it is thread-safe themselv…
- **`max_size`**：Input. Maximum size that can be stored in the location pointed to by message. The output is strictly limited by the size limit max_size, also counting the terminator character \0, which will be automatically appended to the message if there…

### cudnnGetMaxDeviceVersion()

This function returns the maximum SM version that the cuDNN library is aware of and supports natively. Any SM version higher than this would be supported in forward compatibility mode. For more information about forward compatibility, refer to the cuDNN Developer Guide.

```c
size_t cudnnGetMaxDeviceVersion(void);
```

Returns

A size_t type value indicating the latest known SM number for the current version of the library. For example, if NVIDIA Hopper (GH100) is the latest known SM that the library is aware of, the value returned would be 900.

### cudnnGetProperty()

This function writes a specific part of the cuDNN library version number into the provided host storage.

```c
cudnnStatus_t cudnnGetProperty(
    libraryPropertyType     type,
    int                    *value)
```

Parameters

- **`type`**：Input. Enumerant type that instructs the function to report the numerical value of the cuDNN major version, minor version, or the patch level depending on whether type is set to MAJOR_VERSION, MINOR_VERSION, or PATCH_LEVEL.
- **`value`**：Output. Host pointer where the version information should be written.
Returns

- **`CUDNN_STATUS_INVALID_VALUE`**：Invalid value of the type argument.
- **`CUDNN_STATUS_SUCCESS`**：Version information was stored successfully at the provided address.

### cudnnGetStream()

This function retrieves the user CUDA stream programmed in the cuDNN handle. When the user’s CUDA stream is not set in the cuDNN handle, this function reports the null-stream.

```c
cudnnStatus_t cudnnGetStream(
    cudnnHandle_t   handle,
    cudaStream_t   *streamId)
```

Parameters

- **`handle`**：Input. Pointer to the cuDNN handle.
- **`streamID`**：Output. Pointer where the current CUDA stream from the cuDNN handle should be stored.
Returns

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid (NULL) handle.
- **`CUDNN_STATUS_SUCCESS`**：The stream identifier was retrieved successfully.

### cudnnGetVersion()

This function returns the version number of the cuDNN library. It returns the CUDNN_VERSION defined present in the cudnn.h header file. Starting with release R2, the routine can be used to identify dynamically the current cuDNN library used by the application. The defined CUDNN_VERSION can be used to have the same application linked against different cuDNN versions using condit…

```c
size_t cudnnGetVersion()
```

### cudnnGraphVersionCheck()

Cross-library version checker. Each sub-library has a version checker that checks whether its own version matches that of its dependencies.

```c
cudnnStatus_t cudnnGraphVersionCheck(void);
```

Returns

- **`CUDNN_STATUS_SUCCESS`**：The version check passed.
- **`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`**：The versions are inconsistent.

---
上一篇：[[cuDNN940-API-Ch01-Overview]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch02-GraphLibrary-P2]]
