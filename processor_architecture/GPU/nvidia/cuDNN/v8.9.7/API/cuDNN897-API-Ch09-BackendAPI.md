---
title: cuDNN 8.9.7 API Reference Ch09 - cuDNN Backend API
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 9 章：cuDNN Backend API
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 9 章 cuDNN Backend API

> 官方章節：9. cuDNN Backend API

- `cudnnBackend*`：Backend 描述符型別（`cudnnBackendDescriptorType_t`）、屬性（`cudnnBackendAttributeName_t`）與屬性值；各描述符（Operation、OperationGraph、Engine、EngineCfg、ExecutionPlan、VariantPack…）的用途與屬性。是 Graph API 的 C 層入口。

## 官方內容（節錄）
- cudnnBackendCreateDescriptor() creates a descriptor of a specified type.
- cudnnBackendSetAttribute() sets the values of a settable attribute for the descriptor. All required attributes must be set before the next step.
- cudnnBackendFinalize() finalizes the descriptor.
- cudnnBackendGetAttribute() gets the values of an attribute from a finalized descriptor.
The enumeration type cudnnBackendDescriptorType_t enumerates the list of valid cuDNN backend descriptor types. The enumeration type cudnnBackendAttributeName_t enumerates the list of valid attributes. Each descriptor type in cudnnBackendDescriptorType_t has a disjoint subset of valid attribute value…

## 9.1. Data Type References

### 9.1.1. Enumeration Types

#### 9.1.1.1. cudnnBackendAttributeName_t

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
 
    CUDNN_ATTR_ENGINECFG_ENGINE            = 300,
    CUDNN_ATTR_ENGINECFG_INTERMEDIATE_INFO = 301,
    CUDNN_ATTR_ENGINECFG_KNOB_CHOICES      = 302,

    CUDNN_ATTR_EXECUTION_PLAN_HANDLE                     = 400,
...
```

#### 9.1.1.2. cudnnBackendAttributeType_t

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
    CUDNN_TYPE_INT32,
    CUDNN_TYPE_CHAR,
    CUDNN_TYPE_SIGNAL_MODE,
    CUDNN_TYPE_FRACTION,
    CUDNN_TYPE_NORM_MODE,
    CUDNN_TYPE_NORM_FWD_PHASE,
...
```

| cudnnBackendAttributeType_t | Attribute type |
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

#### 9.1.1.3. cudnnBackendBehaviorNote_t

```c
typedef enum {
    CUDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION             = 0,
    CUDNN_BEHAVIOR_NOTE_REQUIRES_FILTER_INT8x32_REORDER = 1,
    CUDNN_BEHAVIOR_NOTE_REQUIRES_BIAS_INT8x32_REORDER   = 2,
    CUDNN_BEHAVIOR_NOTE_TYPE_COUNT,
} cudnnBackendBehaviorNote_t;
```

#### 9.1.1.4. cudnnBackendDescriptorType_t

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
    CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR,
    CUDNN_BACKEND_RESAMPLE_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR,
    CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR,
...
```

#### 9.1.1.5. cudnnBackendHeurMode_t

```c
typedef enum {
    CUDNN_HEUR_MODE_INSTANT  = 0,
    CUDNN_HEUR_MODE_B        = 1,
    CUDNN_HEUR_MODE_FALLBACK = 2,
    CUDNN_HEUR_MODE_A        = 3
}
```

##### Values

- **`CUDNN_HEUR_MODE_A & CUDNN_HEUR_MODE_INSTANT`**：CUDNN_HEUR_MODE_A provides the exact same functionality as CUDNN_HEUR_MODE_INSTANT. The purpose of this renaming is to better match the naming of CUDNN_HEUR_MODE_B. Consider the us…
- ConvScaleBiasAct
- DgradDreluBNBwdWeight
- patterns supported by the runtime fusion engine
- **`CUDNN_HEUR_MODE_B`**：Can utilize the neural net based heuristics to improve generalization performance compared to CUDNN_HEUR_MODE_INSTANT. In cases where the neural net is utilized, inference time on…
- **`CUDNN_HEUR_MODE_FALLBACK`**：This heuristic mode is intended to be used for finding fallback options which provide functional support (without any expectation of providing optimal GPU performance).

#### 9.1.1.6. cudnnBackendKnobType_t

```c
typedef enum {
    CUDNN_KNOB_TYPE_SPLIT_K          = 0,
    CUDNN_KNOB_TYPE_SWIZZLE          = 1,
    CUDNN_KNOB_TYPE_TILE_SIZE        = 2,
    CUDNN_KNOB_TYPE_USE_TEX          = 3,
    CUDNN_KNOB_TYPE_EDGE             = 4,
    CUDNN_KNOB_TYPE_KBLOCK           = 5,
    CUDNN_KNOB_TYPE_LDGA             = 6,
    CUDNN_KNOB_TYPE_LDGB             = 7,
    CUDNN_KNOB_TYPE_CHUNK_K          = 8,
    CUDNN_KNOB_TYPE_SPLIT_H          = 9,
    CUDNN_KNOB_TYPE_WINO_TILE        = 10,
    CUDNN_KNOB_TYPE_MULTIPLY         = 11,
    CUDNN_KNOB_TYPE_SPLIT_K_BUF      = 12,
    CUDNN_KNOB_TYPE_TILEK            = 13,
    CUDNN_KNOB_TYPE_STAGES           = 14,
    CUDNN_KNOB_TYPE_REDUCTION_MODE   = 15,
    CUDNN_KNOB_TYPE_CTA_SPLIT_K_MODE = 16,
    CUDNN_KNOB_TYPE_SPLIT_K_SLC      = 17,
    CUDNN_KNOB_TYPE_IDX_MODE         = 18,
    CUDNN_KNOB_TYPE_SLICED           = 19,
    CUDNN_KNOB_TYPE_SPLIT_RS         = 20,
    CUDNN_KNOB_TYPE_SINGLEBUFFER     = 21,
    CUDNN_KNOB_TYPE_LDGC             = 22,
    CUDNN_KNOB_TYPE_SPECFILT         = 23,
    CUDNN_KNOB_TYPE_KERNEL_CFG       = 24,
    CUDNN_KNOB_TYPE_WORKSPACE        = 25,

    CUDNN_KNOB_TYPE_COUNTS = 26,
} cudnnBackendKnobType_t;
```

#### 9.1.1.7. cudnnBackendLayoutType_t

```c
typedef enum {
    CUDNN_LAYOUT_TYPE_PREFERRED_NCHW   = 0,
    CUDNN_LAYOUT_TYPE_PREFERRED_NHWC   = 1,
    CUDNN_LAYOUT_TYPE_PREFERRED_PAD4CK = 2,
    CUDNN_LAYOUT_TYPE_PREFERRED_PAD8CK = 3,
    CUDNN_LAYOUT_TYPE_COUNT            = 4,
} cudnnBackendLayoutType_t;
```

#### 9.1.1.8. cudnnBackendNormFwdPhase_t

```c
typedef enum {
    CUDNN_NORM_FWD_INFERENCE = 0,
    CUDNN_NORM_FWD_TRAINING  = 1,
} cudnnBackendNormFwdPhase_t;
```

#### 9.1.1.9. cudnnBackendNormMode_t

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

} cudnnBackendNormMode_t
```

#### 9.1.1.10. cudnnBackendNumericalNote_t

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
    CUDNN_NUMERICAL_NOTE_TYPE_COUNT,
} cudnnBackendNumericalNote_t;
```

#### 9.1.1.11. cudnnBackendTensorReordering_t

```c
typedef enum {
    CUDNN_TENSOR_REORDERING_NONE    = 0,
    CUDNN_TENSOR_REORDERING_INT8x32 = 1,
    CUDNN_TENSOR_REORDERING_F16x16  = 2,
} cudnnBackendTensorReordering_t;
```

#### 9.1.1.12. cudnnBnFinalizeStatsMode_t

```c
typedef enum {
    CUDNN_BN_FINALIZE_STATISTICS_TRAINING  = 0,
    CUDNN_BN_FINALIZE_STATISTICS_INFERENCE = 1,
} cudnnBnFinalizeStatsMode_t;
```

| BN Statistics Mode | Description |
|---|---|
| CUDNN_BN_FINALIZE_STATISTICS_TRAINING | Computes the equivalent scale and bias from ySum, ySqSum and learned scale, bias. Optionally, update running statistics and genera… |
| CUDNN_BN_FINALIZE_STATISTICS_INFERENCE | Computes the equivalent scale and bias from the learned running statistics and the learned scale, bias. |

#### 9.1.1.13. cudnnFraction_t

```c
typedef struct cudnnFractionStruct {
    int64_t numerator;
    int64_t denominator;
} cudnnFraction_t;
```

#### 9.1.1.14. cudnnGenStatsMode_t

##### Values

- **`CUDNN_GENSTATS_SUM_SQSUM`**：In this mode, the sum and sum of squares of the input tensor along the specified dimensions are computed and written out. The reduction dimensions currently supported are limited p…

#### 9.1.1.15. cudnnPaddingMode_t

```c
typedef enum {
    CUDNN_ZERO_PAD     = 0,
    CUDNN_NEG_INF_PAD  = 1,
    CUDNN_EDGE_VAL_PAD = 2,
} cudnnPaddingMode_t;
```

#### 9.1.1.16. cudnnPointwiseMode_t

##### Values

- **`CUDNN_POINTWISE_ADD`**：In this mode, a pointwise addition between two tensors is computed.
- **`CUDNN_POINTWISE_ADD_SQUARE`**：In this mode, a pointwise addition between the first tensor and the square of the second tensor is computed.
- **`CUDNN_POINTWISE_DIV`**：In this mode, a pointwise true division of the first tensor by second tensor is computed.
- **`CUDNN_POINTWISE_MAX`**：In this mode, a pointwise maximum is taken between two tensors.
- **`CUDNN_POINTWISE_MIN`**：In this mode, a pointwise minimum is taken between two tensors.
- **`CUDNN_POINTWISE_MOD`**：In this mode, a pointwise floating-point remainder of the first tensor's division by the second tensor is computed.
- **`CUDNN_POINTWISE_MUL`**：In this mode, a pointwise multiplication between two tensors is computed.
- **`CUDNN_POINTWISE_POW`**：In this mode, a pointwise value from the first tensor to the power of the second tensor is computed.
- **`CUDNN_POINTWISE_SUB`**：In this mode, a pointwise subtraction between two tensors is computed.
- **`CUDNN_POINTWISE_ABS`**：In this mode, a pointwise absolute value of the input tensor is computed.
- **`CUDNN_POINTWISE_CEIL`**：In this mode, a pointwise ceiling of the input tensor is computed.
- **`CUDNN_POINTWISE_COS`**：In this mode, a pointwise trigonometric cosine of the input tensor is computed.
- **`CUDNN_POINTWISE_EXP`**：In this mode, a pointwise exponential of the input tensor is computed.
- **`CUDNN_POINTWISE_FLOOR`**：In this mode, a pointwise floor of the input tensor is computed.
- **`CUDNN_POINTWISE_LOG`**：In this mode, a pointwise natural logarithm of the input tensor is computed.
- **`CUDNN_POINTWISE_NEG`**：In this mode, a pointwise numerical negative of the input tensor is computed.
- **`CUDNN_POINTWISE_RSQRT`**：In this mode, a pointwise reciprocal of the square root of the input tensor is computed.
- **`CUDNN_POINTWISE_SIN`**：In this mode, a pointwise trigonometric sine of the input tensor is computed.
- **`CUDNN_POINTWISE_SQRT`**：In this mode, a pointwise square root of the input tensor is computed.
- **`CUDNN_POINTWISE_TAN`**：In this mode, a pointwise trigonometric tangent of the input tensor is computed.
- **`CUDNN_POINTWISE_ERF`**：In this mode, a pointwise Error Function is computed.
- **`CUDNN_POINTWISE_IDENTITY`**：In this mode, no computation is performed. As with other pointwise modes, this mode provides implicit conversions by specifying the data type of the input tensor as one type, and t…
- **`CUDNN_POINTWISE_RELU_FWD`**：In this mode, a pointwise rectified linear activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_TANH_FWD`**：In this mode, a pointwise tanh activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SIGMOID_FWD`**：In this mode, a pointwise sigmoid activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_ELU_FWD`**：In this mode, a pointwise Exponential Linear Unit activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_FWD`**：In this mode, a pointwise Gaussian Error Linear Unit activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SOFTPLUS_FWD`**：In this mode, a pointwise softplus activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_SWISH_FWD`**：In this mode, a pointwise swish activation function of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_APPROX_TANH_FWD`**：In this mode, a pointwise tanh approximation of the Gaussian Error Linear Unit activation function of the input tensor is computed. The tanh GELU approximation is computed as 0.5 x…
- **`CUDNN_POINTWISE_RELU_BWD`**：In this mode, a pointwise first derivative of rectified linear activation of the input tensor is computed.
- **`CUDNN_POINTWISE_TANH_BWD`**：In this mode, a pointwise first derivative of tanh activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SIGMOID_BWD`**：In this mode, a pointwise first derivative of sigmoid activation of the input tensor is computed.
- **`CUDNN_POINTWISE_ELU_BWD`**：In this mode, a pointwise first derivative of Exponential Linear Unit activation of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_BWD`**：In this mode, a pointwise first derivative of Gaussian Error Linear Unit activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SOFTPLUS_BWD`**：In this mode, a pointwise first derivative of softplus activation of the input tensor is computed.
- **`CUDNN_POINTWISE_SWISH_BWD`**：In this mode, a pointwise first derivative of swish activation of the input tensor is computed.
- **`CUDNN_POINTWISE_GELU_APPROX_TANH_BWD`**：In this mode, a pointwise first derivative of the tanh approximation of the Gaussian Error Linear Unit activation of the input tensor is computed. This is computed as 0.5   ( 1 + t…
- **`CUDNN_POINTWISE_CMP_EQ`**：In this mode, a pointwise truth value of the first tensor equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_NEQ`**：In this mode, a pointwise truth value of the first tensor not equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_GT`**：In this mode, a pointwise truth value of the first tensor greater than the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_GE`**：In this mode, a pointwise truth value of the first tensor greater than equal to the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_LT`**：In this mode, a pointwise truth value of the first tensor less than the second tensor is computed.
- **`CUDNN_POINTWISE_CMP_LE`**：In this mode, a pointwise truth value of the first tensor less than equal to the second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_AND`**：In this mode, a pointwise truth value of the first tensor logical AND second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_OR`**：In this mode, a pointwise truth value of the first tensor logical OR second tensor is computed.
- **`CUDNN_POINTWISE_LOGICAL_NOT`**：In this mode, a pointwise truth value of input tensor's logical NOT is computed.
- **`CUDNN_POINTWISE_GEN_INDEX`**：In this mode, a pointwise index value of the input tensor is generated along a given axis.
- **`CUDNN_POINTWISE_BINARY_SELECT`**：In this mode, a pointwise value is selected amongst two input tensors based on a given predicate tensor.
- **`CUDNN_POINTWISE_RECIPROCAL`**：In this mode, a pointwise reciprocal of the input tensor is computed. In other words, for every element x in the input tensor, 1/x is computed.

#### 9.1.1.17. cudnnResampleMode_t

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

#### 9.1.1.18. cudnnRngDistribution_t

```c
typedef enum {
    CUDNN_RNG_DISTRIBUTION_BERNOULLI,
    CUDNN_RNG_DISTRIBUTION_UNIFORM,
    CUDNN_RNG_DISTRIBUTION_NORMAL,
} cudnnRngDistribution_t;
```

##### Values

- **`CUDNN_RNG_DISTRIBUTION_BERNOULLI`**：In this mode, the bernoulli distribution is used for the random number generation. The attribute CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY can be used to specify the probability of…
- **`CUDNN_RNG_DISTRIBUTION_UNIFORM`**：In this mode, the normal distribution is used for the random number generation. The attribute CUDNN_ATTR_RNG_NORMAL_DIST_MEAN and CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION can…

#### 9.1.1.19. cudnnSignalMode_t

```c
typedef enum {
    CUDNN_SIGNAL_SET  = 0,
    CUDNN_SIGNAL_WAIT = 1,
} cudnnSignalMode_t;
```

##### Values

- **`CUDNN_SIGNAL_SET`**：In this mode, the flag variable is updated with the provided signal value atomically.
- **`CUDNN_SIGNAL_WAIT`**：In this mode, the operation blocks until the flag variable keeps comparing equal to the provided signal value.

### 9.1.2. Data Types Found In cudnn_backend.h

#### 9.1.2.1. cudnnBackendDescriptor_t

Attributes of a descriptor can be set using cudnnBackendSetAttribute(). After all required attributes of a descriptor are set, the descriptor can be finalized by cudnnBackendFinalize(). From a finalized descriptor, one can query its queryable attributes using cudnnBackendGetAttribute(). Finally, the…

## 9.2. API Functions

### 9.2.1. cudnnBackendCreateDescriptor()

```c
cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t descriptorType, cudnnBackendDescriptor_t *descriptor)
```

#### Parameters

- **`descriptorType`**：Input. One among the enumerated cudnnBackendDescriptorType_t.
- **`descriptor`**：Input. Pointer to an instance of cudnnBackendDescriptor_t to be created.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The creation was successful.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Creating a descriptor of a given type is not supported.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The memory allocation failed.
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.2. cudnnBackendDestroyDescriptor()

```c
cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_tdescriptor)
```

#### Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t previously created by cudnnBackendCreateDescriptor().

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The memory was destroyed successfully.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The destruction of memory failed.
- **`Undefined Behavior`**：The descriptor was altered between the Create and Destroy Descriptor.
- **`Undefined`**：The value pointed by the descriptor will be Undefined after the memory is free and done.
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.3. cudnnBackendExecute()

```c
cudnnStatus_ cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t varianPack)
```

#### Parameters

- **`executionPlan`**：Input. Pointer to the cuDNN handle to be destroyed.
- **`variantPack`**：Input. Pointer to the finalized VariantPack consisting of: Data pointer for each non-virtual pointer of the operation set in the execution plan. Pointer to user-allocated workspace…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The ExecutionPlan was executed successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An incorrect or inconsistent value is encountered. Some examples: A required data pointer is invalid.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Some internal errors were encountered.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：An error was encountered executing the plan with the variant pack.
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.4. cudnnBackendFinalize()

```c
cudnnStatus_t cudnnbBackendFinalize(cudnnBackendDescriptor descriptor)
```

cudnnBackendFinalize() also checks all the attributes set between the create/initialization and finalize phase. If successful, cudnnBackendFinalize() returns CUDNN_STATUS_SUCCESS and the finalized state of the descriptor is set to true. In this state, setting attributes using cudnnBackendSetAttribut…

#### Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t to finalize.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid descriptor attribute values or combination thereof is encountered.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：Descriptor attribute values or combinations therefore not supported by the current version of cuDNN are encountered.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：Some internal errors are encountered.
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.5. cudnnBackendGetAttribute()

```c
cudnnStatus_t cudnnBackendGetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t requestedElementCount,
    int64_t *elementCount,
    void *arrayOfElements);
```

#### Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t whose attribute the user wants to retrieve.
- **`attributeName`**：Input. The name of the attribute being get from the on the descriptor.
- **`attributeType`**：Input. The type of attribute.
- **`requestedElementCount`**：Input. Number of elements to output to arrayOfElements.
- **`elementCount`**：Input. Output pointer for the number of elements the descriptor attribute has. Note that cudnnBackendGetAttribute() will only write the least of this and requestedElementCount elem…
- **`arrayOfElements`**：Input. Array of elements of the datatype of the attributeType. The datatype of the attributeType is listed in the mapping table of cudnnBackendAttributeType_t.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The attributeName was given to the descriptor successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：One or more invalid or inconsistent argument values were encountered. Some examples: attributeName is not a valid attribute for the descriptor. attributeType is not one of the vali…
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The descriptor has not been successfully finalized using cudnnBackendFinalize().
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.6. cudnnBackendInitialize()

```c
cudnnStatus_t cudnnBackendInitialize(cudnnBackendDescriptor_t descriptor, cudnnBackendDescriptorType_t descriptorType, size_t sizeInBytes)
```

#### Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t to be initialized.
- **`descriptorType`**：Input. Enumerated value for the type of cuDNN backend descriptor.
- **`sizeInBytes`**：Input. Size of memory pointed to by descriptor.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The memory was initialized successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：An invalid or inconsistent argument value is encountered. For example: descriptor is a nullptr sizeInBytes is less than the size required by the descriptor type
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

### 9.2.7. cudnnBackendSetAttribute()

```c
cudnnStatus_t cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType,
    int64_t elementCount,
    void *arrayOfElements);
```

#### Parameters

- **`descriptor`**：Input. Instance of cudnnBackendDescriptor_t whose attribute is being set.
- **`attributeName`**：Input. The name of the attribute being set on the descriptor.
- **`attributeType`**：Input. The type of attribute.
- **`elementCount`**：Input. Number of elements being set.
- **`arrayOfElements`**：Input. The starting location for an array from where to read the values from. The elements of the array are expected to be of the datatype of the attributeType. The datatype of the…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The attributeName was set to the descriptor.
- **`CUDNN_STATUS_NOT_INITIALIZED`**：The backend descriptor pointed to by the descriptor is already in the finalized state.
- **`CUDNN_STATUS_BAD_PARAM`**：The function is called with arguments that correspond to invalid values. Some possible causes are: attributeName is not a settable attribute of descriptor attributeType is incorrec…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The value(s) to which the attributes are being set is not supported by the current version of cuDNN.
Additional return values depend on the arguments used as explained in the cuDNN Backend API.

## 9.3. Backend Descriptor Types

### 9.3.1. CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_CONVOLUTION_COMP_TYPE`**：The compute type of the convolution operator. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_CONV_MODE`**：Convolution or cross-correlation mode. CUDNN_TYPE_CONVOLUTION_MODE; one element. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_DILATIONS`**：Filter dilation. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES`**：Filter stride. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS`**：Padding at the beginning of each spatial dimension. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_POST_PADDINGS`**：Padding at the end of each spatial dimension. CUDNN_TYPE_INT64; one or more, but at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS`**：The number of spatial dimensions in the convolution. CUDNN_TYPE_INT64, one element. Required attribute.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：An elemCount argument for setting CUDNN_ATTR_CONVOLUTION_DILATIONS, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, and CUDNN_ATTR_CONVOLUTION_POST_PADD…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.2. CUDNN_BACKEND_ENGINE_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_ENGINE_OPERATION_GRAPH`**：The operation graph to compute. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_ENGINE_GLOBAL_INDEX`**：The index for the engine. CUDNN_TYPE_INT64; one element. Valid values are between 0 and CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT-1. Required attribute.
- **`CUDNN_ATTR_ENGINE_KNOB_INFO`**：The descriptors of performance knobs of the engine. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR. Read-only attribute.
- **`CUDNN_ATTR_ENGINE_NUMERICAL_NOTE`**：The numerical attributes of the engine. CUDNN_TYPE_NUMERICAL_NOTE; zero or more elements. Read-only attribute.
- **`CUDNN_ATTR_ENGINE_LAYOUT_INFO`**：The preferred tensor layouts of the engine. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR. Read-only attribute.
- **`CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE`**：The behavior attributes of the engine. CUDNN_TYPE_BEHAVIOR_NOTE; zero or more elements. Read-only attribute.
- **`CUDNN_ATTR_ENGINE_SM_COUNT_TARGET`**：The number of SMs to target. CUDNN_TYPE_INT32; one element. Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used. Opt…

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The descriptor attribute set is not supported by the current version of cuDNN. Some examples include: The value of CUDNN_ATTR_ENGINE_GLOBAL_INDEX is not in a valid range.
- **`CUDNN_STATUS_BAD_PARAM`**：The descriptor attribute set is inconsistent or in an unexpected state. Some examples include: The operation graph descriptor set is not already finalized.

### 9.3.3. CUDNN_BACKEND_ENGINECFG_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_ENGINECFG_ENGINE`**：The backend engine. CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_ENGINE_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_ENGINECFG_KNOB_CHOICES`**：The engine tuning knobs and choices. CUDNN_TYPE_BACKEND_DESCRIPTOR: zero or more elements, backend descriptors of type CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR.
- **`CUDNN_ATTR_ENGINECFG_INTERMEDIATE_INFO`**：Information of the computational intermediate of this engine config. CUDNN_TYPE_BACKEND_DESCRIPTOR: one element, a backend descriptor of type CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRI…

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The descriptor attribute set is not supported by the current version of cuDNN. Some examples include: The value knob.

### 9.3.4. CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH`**：The operation graph for which heuristics result in a query.
- **`CUDNN_TYPE_BACKEND_DESCRIPTOR`**：One element. Required attribute.
- **`CUDNN_ATTR_ENGINEHEUR_MODE`**：The heuristic mode to query the result. CUDNN_TYPE_HEUR_MODE; one element. Required attribute.
- **`CUDNN_ATTR_ENGINEHEUR_RESULTS`**：The result of the heuristics query. CUDNN_TYPE_BACKEND_DESCRIPTOR; zero or more elements of descriptor type CUDNN_BACKEND_ENGINECFG_DESCRIPTOR. Get-only attribute.
- **`CUDNN_ATTR_ENGINEHEUR_SM_COUNT_TARGET`**：The number of SMs to target. CUDNN_TYPE_INT32; one element. Valid values are between 0 and the number of SMs on the device, where 0 is default meaning all the SMs will be used. Opt…

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.5. CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_EXECUTION_PLAN_HANDLE`**：A cuDNN handle. CUDNN_TYPE_HANDLE; one element. Required attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG`**：An engine configuration to execute. CUDNN_BACKEND_ENGINECFG_DESCRIPTOR; one element. Required attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS`**：Unique identifiers of intermediates to compute. CUDNN_TYPE_INT64; zero or more elements. Optional attribute. If set, the execution plan will only compute the specified intermediate…
- **`CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS`**：Unique identifiers of precomputed intermediates. CUDNN_TYPE_INT64; zero or more elements. Optional attribute. If set, the plan will expect and use pointers for each intermediate in…
- **`CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE`**：The size of the workspace buffer required to execute this plan. CUDNN_TYPE_INT64; one element. Read-only attribute.
- **`CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION`**：The JSON representation of the serialized execution plan. Serialization and deserialization can be done by getting and setting this attribute, respectively. CUDNN_TYPE_CHAR; many e…

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.6. CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR

This is a read-only descriptor. Users cannot set the descriptor attributes or finalize the descriptor. User query for a finalized descriptor from an engine config descriptor.

#### Attributes

- **`CUDNN_ATTR_INTERMEDIATE_INFO_UNIQUE_ID`**：A unique identifier of the intermediate. CUDNN_TYPE_INT64; one element. Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_SIZE`**：The required device memory size for the intermediate. CUDNN_TYPE_INT64; one element. Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_DATA_UIDS`**：UID of tensors on which the intermediate depends. CUDNN_TYPE_INT64; zero or more elements. Read-only attribute.
- **`CUDNN_ATTR_INTERMEDIATE_INFO_DEPENDENT_ATTRIBUTES`**：Placeholder for future implementation.

#### Finalization

User does not finalize this descriptor. cudnnBackendFinalize(desc) with a backend intermediate descriptor returns CUDNN_STATUS_NOT_SUPPORTED.

### 9.3.7. CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE`**：The type of knobs to be set. CUDNN_TYPE_KNOB_TYPE: one element. Required attribute.
- **`CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE`**：CUDNN_TYPE_INT64: one element. Required attribute.

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The knob choice descriptor was finalized successfully.

### 9.3.8. CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_KNOB_INFO_TYPE`**：The type of the performance knob. CUDNN_TYPE_KNOB_TYPE: one element. Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_MAXIMUM_VALUE`**：The smallest valid value choice value for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_MINIMUM_VALUE`**：The largest valid choice value for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.
- **`CUDNN_ATTR_KNOB_INFO_STRIDE`**：The stride of valid choice values for this knob. CUDNN_TYPE_INT64: one element. Read-only attribute.

#### Finalization

This descriptor is read-only; it is retrieved and finalized from a cuDNN backend engine configuration descriptor. Users cannot set or finalize.

### 9.3.9. CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_LAYOUT_INFO_TENSOR_UID`**：The UID of the tensor. CUDNN_TYPE_INT64; one element. Read-only attribute.
- **`CUDNN_ATTR_LAYOUT_INFO_TYPES`**：The preferred layout of the tensor. CUDNN_TYPE_LAYOUT_TYPE: zero or more element cudnnBackendLayoutType_t. Read-only attribute.

#### Finalization

This descriptor is read-only; it is retrieved and finalized from a cuDNN backend engine configuration descriptor. Users cannot set its attribute or finalize it.

### 9.3.10. CUDNN_BACKEND_MATMUL_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_MATMUL_COMP_TYPE`**：The compute precision used for the matmul operation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.11. CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR

This operation also supports an in-place mode, where one of the input tensors is already assumed to be at the correct location in the output tensor, that is, they share the same device buffer.

#### Attributes

- **`CUDNN_ATTR_OPERATION_CONCAT_AXIS`**：The dimension which tensors are being concatenated over. Type: CUDNN_TYPE_INT64 Required attribute.
- **`CUDNN_ATTR_OPERATION_CONCAT_INPUT_DESCS`**：A vector of input tensor descriptors, which are concatenated in the same order as provided in this vector. CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CU…
- **`CUDNN_ATTR_OPERATION_CONCAT_INPLACE_INDEX`**：The index of input tensor in the vector of input tensor descriptors that is already present in-place in the output tensor. Type: CUDNN_TYPE_INT64 Optional attribute.
- **`CUDNN_ATTR_OPERATION_CONCAT_OUTPUT_DESC`**：The output tensor descriptor for the result from concatenation of input tensors. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Requ…

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes: The tensors involved in the operation should have the same shape in all dimensions except the dimens…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.12. CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX`**：The image gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY`**：The response gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.

#### Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor DX, W, and DY are bound based on the same interpretations as the X, W, and Y tensor dimensions described in the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR section.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible cause: The DX, W, and DY tensors do not constitute a valid convolution operation under the convolution opera…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.13. CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute. Required to be set befo…
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set befo…
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X`**：The image gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set before f…
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY`**：The response gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute. Required to be set befor…

#### Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor X, DW, and DY are bound based on the same interpretations as the X, W, and Y tensor dimensions described in the CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR section.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible cause: The X, DW, and DY tensors do not constitute a valid convolution operation under the convolution opera…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.14. CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA`**：The alpha value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required to be set before finalization.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA`**：The beta value. CUDNN_TYPE_FLOAT or CUDNN_TYPE_DOUBLE; one or more elements. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC`**：The convolution operator descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W`**：The convolution filter tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X`**：The image tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y`**：The response tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS`**：The number of spatial dimensions in the convolution. CUDNN_TYPE_INT64, one element. Required attribute.

#### Finalization

In finalizing the convolution operation, the tensor dimensions of the tensor X, W, and Y are bound based on the following interpretations:

The CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS attribute of CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC is the number of spatial dimension of the convolution. The number of dimensions for tensor X, W, and Y must be larger than the number of spatial dimensions by 2 or 3 depending on how users choose…

- X tensor dimension and stride arrays are [N, GC, …]
- W tensor dimension and stride arrays are [KG, C, …]
- Y tensor dimension and stride arrays are [N, GK, …]
- X tensor dimension and stride arrays are [N, G, C, …]
- W tensor dimension and stride arrays are [G, K, C, …]
- Y tensor dimension and stride arrays are [N, G, K, …]
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible cause: The X, W, and Y tensors do not constitute a valid convolution operation under the convolution operato…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.15. CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATION_GENSTATS_MODE`**：Sets the CUDNN_TYPE_GENSTATS_MODEof the operation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_MATH_PREC`**：The math precision of the computation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_XDESC`**：Sets the descriptor for the input tensor X. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC`**：Sets the descriptor for the output tensor sum. This attribute is required.
- **`CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC`**：Sets the descriptor for the output tensor quadraticsum. This attribute is required.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes are: The number of dimensions do not match between the input and output tensors. The input/output ten…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.16. CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Single matmul | M x K | K x N | M x N |

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Single matmul | 1 x M x K | 1 x K x N | 1 x M x N |
| Batch matmul | B x M x K | B x K x N | B x M x N |
| Broadcast A | (B/c) x M x K | B x K x N |  |
| Broadcast B | B x M x K | (B/c) x K x N |  |

- B indicates the batch size
- M is the number of rows of the matrix A
- K is the number or columns of the input matrix A (which is the same as the number of rows as the input matrix B)
- N is the number of columns of the input matrix B
- c is a constant integer and a factor of B.
If either the batch size of matrix A or B is set to B/c, this indicates that the matrix will be broadcasted in the batch matmul. The resulting output matrix C will be a tensor of B x M x N.

| Case | Matrix A | Matrix B | Matrix C |
|---|---|---|---|
| Multiple batched matmul | B1 x 1 x B3 x M x K | 1 x B2 x (B3/c) x K x N | B1 x B2 x B3 x M x N |

The functionality of having multiple batch dimensions allows you to have layouts where the batch is not packed at a single stride. This case is especially seen in multi-head attention. c is only allowed to be B (leading to a batch dimension for 1) for matmul and matmul fusions. The other possible va…

The addressing of the matrix elements from a given tensor can be specified using strides in the tensor descriptor. The strides represent the spacing between elements for each tensor dimension. Considering a matrix tensor A (B x M x N) with strides [BS, MS, NS], it indicates that the actual matrix el…

- The most basic case is a fully packed row-major batch matrix, without any consideration of leading dimension or transpose. In this case, BS = M*N, MS = N and NS = 1.
- Matrix transpose can be achieved by exchanging the inner and outer dimensions using strides. Namely: To specify a non-transposed matrix: BS = M*N, MS = N and NS = 1. To specify mat…
- To specify a non-transposed matrix: BS = M*N, MS = N and NS = 1.
- To specify matrix transpose: BS = M*N, MS = 1 and NS = M.
- Leading dimension, a widely used concept in BLAS-like APIs, describes the inner dimension of the 2D array memory allocation (as opposed to the conceptual matrix dimension). It rese…
Other commonly used GEMM features, such as alpha/beta output blending, can also be achieved using this matmul operation along with other pointwise operations.

#### Attributes

The commonly used GEMM operation can also be achieved using this matmul operation along with other pointwise operations for output blending.

- **`CUDNN_ATTR_OPERATION_MATMUL_ADESC`**：The matrix A descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_BDESC`**：The matrix B descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_CDESC`**：The matrix C descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT`**：Number of matmul operations to perform in the batch on matrix. Default = 1. CUDNN_TYPE_INT64; one element. Default value is 1.
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC`**：The tensor gemm_m_override descriptor. Allows you to override the M dimension of a batch matrix multiplication through this tensor. It is only supported as documented in the Fused…
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_N_OVERRIDE_DESC`**：The tensor gemm_n_override descriptor. Allows you to override the N dimension of a batch matrix multiplication through this tensor. It is only supported as documented in the Fused…
- **`CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC`**：The tensor gemm_k_override descriptor. Allows you to override the K dimension of a batch matrix multiplication through this tensor. It is only supported as documented in the Fused…
- **`CUDNN_ATTR_OPERATION_MATMUL_DESC`**：The matmul operation descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_MATMUL_DESCRIPTOR. Required attribute.

#### Finalization

In the finalization of the matmul operation, the tensor dimensions of the matrices A, B and C will be checked to ensure that they satisfy the requirements of matrix multiplication:

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. Some possible cause: If not all of the matrices A, B and C are at least rank-2 tensors.
- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes: The CUDNN_ATTR_OPERATION_MATMUL_IRREGULARLY_STRIDED_BATCH_COUNT specified is a negative value. The C…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.17. CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR

#### Limitations

- Does not support CUDNN_GROUP_NORM mode.
| CUDNN_ATTR_OPERATION_NORM_BWD_MODE |  |  |  |  |
|---|---|---|---|---|
| CUDNN_LAYER_NORM | CUDNN_INSTANCE_NORM | CUDNN_BATCH_NORM | CUDNN_GROUP_NORM | CUDNN_RMS_NORM |
| Yes | Yes | Yes | No | Yes |

#### Attributes

- **`CUDNN_ATTR_OPERATION_NORM_BWD_MODE`**：Chooses the normalization mode for the norm backward operation. CUDNN_TYPE_NORM_MODE; one element. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC`**：Saved mean input tensor descriptor for reusing the mean computed during the forward computation of the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type…
- **`CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC`**：Saved inverse variance input tensor descriptor for reusing the mean computed during the forward computation of the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of des…
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC`**：Gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC`**：Gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC`**：Normalization scale descriptor. Note that the bias descriptor is not necessary for the backward pass. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TE…
- **`CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC`**：Scalar input tensor descriptor for the epsilon value. The epsilon values are needed only if the saved mean and variances are not passed as inputs to the operation. CUDNN_TYPE_BACKE…
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC`**：Scale gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC`**：Bias gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC`**：Input gradient tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS`**：Vector of tensor descriptors for the communication buffers used in multi-GPU normalization. Typically, one buffer is provided for every GPU in the node. This is an optional attribu…

#### Finalization

In the finalization stage, the attributes are checked to ensure there are no conflicts.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes are: The tensor dimensions of the gradient tensors dY, dX, and input tensor X, do not match. The chan…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.18. CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR

#### Limitations

- Does not support CUDNN_GROUP_NORM mode.
- Batch norm only supports forward training and not forward inference.
| CUDNN_ATTR_OPERATION_NORM_FWD_PHASE | CUDNN_ATTR_OPERATION_NORM_FWD_MODE |  |  |  |  |
|---|---|---|---|---|---|
| CUDNN_LAYER_NORM | CUDNN_INSTANCE_NORM | CUDNN_BATCH_NORM | CUDNN_GROUP_NORM | CUDNN_RMS_NORM |  |
| CUDNN_NORM_FWD_TRAINING | Yes | Yes | Yes | No | Yes |
| CUDNN_NORM_FWD_INFERENCE | Yes | Yes | No | No | Yes |

#### Attributes

- **`CUDNN_ATTR_OPERATION_NORM_FWD_MODE`**：Chooses the normalization mode for the norm forward operation. CUDNN_TYPE_NORM_MODE; one element. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_PHASE`**：Selects the training or inference phase for the norm forward operation. CUDNN_TYPE_NORM_FWD_PHASE; one element. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC`**：Estimated mean input tensor descriptor for the inference phase and the computed mean output tensor descriptor for the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC`**：Estimated inverse variance input tensor descriptor for the inference phase and the computed inverse variance output tensor descriptor for the training phase. CUDNN_TYPE_BACKEND_DES…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC`**：Normalization scale input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC`**：Normalization bias input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC`**：Scalar input tensor descriptor for the epsilon value used in normalization calculation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTO…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC`**：Scalar input tensor descriptor for the exponential average factor value used in running stats computation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKE…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC`**：Input running mean tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DES…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC`**：Input running variance tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_MEAN_DESC`**：Output running mean tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DE…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC`**：Output running variance tensor descriptor for the running stats computation in the training phase. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSO…
- **`CUDNN_ATTR_OPERATION_NORM_FWD_YDESC`**：Tensor descriptor for the output of the normalization operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS`**：Vector of tensor descriptors for the communication buffers used in multi-GPU normalization. Typically, one buffer is provided for every GPU in the node. This is an optional attribu…

#### Finalization

In the finalization stage, the attributes are checked to ensure there are no conflicts.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes are: The output tensor dimensions do not match the input tensor dimensions. The channel count C for t…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.19. CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR

For a list of supported operations, refer to the cudnnPointwiseMode_t section.

For dual-input pointwise operations, broadcasting is assumed when a tensor dimension in one of the tensors is 1 while the other tensors corresponding dimension is not 1.

For three-input single-output pointwise operations, we do not support broadcasting in any tensor.

This opaque struct can be created with cudnnBackendCreateDescriptor() (CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR).

#### Attributes

- **`CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR`**：Sets the descriptor containing the mathematical settings of the pointwise operation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_POINTWISE_XDESC`**：Sets the descriptor for the input tensor X . This attribute is required for pointwise mathematical functions or activation forward propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_BDESC`**：If the operation requires 2 inputs, such as add or multiply, this attribute sets the second input tensor β. If the operation requires only 1 input, this field is not used and shoul…
- **`CUDNN_ATTR_OPERATION_POINTWISE_YDESC`**：Sets the descriptor for the output tensor Y . This attribute is required for pointwise mathematical functions or activation forward propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_TDESC`**：Sets the descriptor for the tensor T. This attribute is required for CUDNN_ATTR_POINTWISE_MODE set to CUDNN_POINTWISE_BINARY_SELECT and acts as the mask based on which the selectio…
- **`CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1`**：Sets the scalar alpha1 value in the equation. Can be in float or half. This attribute is optional, if not set, the default value is 1.0.
- **`CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2`**：If the operation requires two inputs, such as add or multiply, this attribute sets the scalar alpha2 value in the equation. Can be in float or half. This attribute is optional, if…
- **`CUDNN_ATTR_OPERATION_POINTWISE_DXDESC`**：Sets the descriptor for the output tensor dX . This attribute is required for pointwise activation back propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_DYDESC`**：Sets the descriptor for the input tensor dY . This attribute is required for pointwise activation back propagation computations.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes are: The number of dimensions do not match between the input and output tensors. The input/output ten…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.20. CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR

```c
cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR,
        &desc);
```

The output tensor Y should be the size as that of input tensor X, except dimensions where its size is 1.

There is a special use case for Grouped Query Attention and Multi Query Attention in cuDNN Fused Flash Attention where some dimensions in the output tensor Y can also be factors of the corresponding dimensions in the input tensor X.

#### Attributes

- **`CUDNN_ATTR_OPERATION_REDUCTION_XDESC`**：The matrix X descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_REDUCTION_YDESC`**：The matrix Y descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_REDUCTION_DESC`**：The reduction operation descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_REDUCTION_DESCRIPTOR. Required attribute.

#### Finalization

In the finalization of the reduction operation, the dimensions of tensors X and Y are checked to ensure that they satisfy the requirements of the reduction operation.

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some possible causes: The dimensions of the tensors X and Y do not satisfy the requirements of the reduction operation.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.21. CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC`**：Resample operation descriptor (CUDNN_BACKEND_RESAMPLE_DESCRIPTOR) instance containing metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CU…
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC`**：Input tensor gradient descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC`**：Output tensor gradient descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC`**：Tensor containing maxpool or nearest neighbor resampling indices to be used in backprop. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPT…
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA`**：Sets the alpha parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 1.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA`**：Sets the beta parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 0.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC`**：Input tensor X descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute. Required for NCHW layout.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC`**：Input tensor Y descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute. Required for NCHW layout

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Possible causes are: The output shape calculated based on the padding and strides does not match the given output tensor d…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.22. CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR

The resampling mode acts independently on each spatial dimension. For spatial dimension i , the output spatial dimension size y_i can be calculated by combining input image’s spatial dimension size x_i , post padding post_i , pre padding pre_i , stride s_i , window size w_i as: y_i = 1+(x_i + post_i…

#### Attributes

- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC`**：Resample operation descriptor (CUDNN_BACKEND_RESAMPLE_DESCRIPTOR) instance containing metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CU…
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC`**：Output tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC`**：Tensor containing maxpool or nearest neighbor resampling indices to be used in backprop. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPT…
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA`**：Sets the alpha parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 1.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA`**：Sets the beta parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 0.0.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Possible causes are: The output shape calculated based on the padding and strides does not match the given output tensor d…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.23. CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR

The random numbers are generated using a Philox random number generator (RNG) as described in Pytorch. The Philox object takes a seed value, a subsequence for starting the generation, and an offset for the subsequence. Seed and offset can be set by using the attributes. The subsequence is internally…

#### Attributes

- **`CUDNN_ATTR_OPERATION_RNG_DESC`**：Rng descriptor (CUDNN_BACKEND_RNG_DESCRIPTOR) instance containing metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RNG_DESC…
- **`CUDNN_ATTR_OPERATION_RNG_YDESC`**：Output tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_RNG_SEED`**：Sets the seed for the random number generator which creates the Y tensor. It can be a host INT64 value or a backend descriptor binded to a value on the device. Only supports a tens…
- **`CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC`**：Tensor descriptor for the offset used in the RNG Philox object. Only supports a tensor with all dimensions set to 1 and all strides set to 1. CUDNN_TYPE_BACKEND_DESCRIPTOR; one ele…

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC or CUDNN_ATTR_OPERATION_RNG_SEED do not have all dimensions and strides set to 1.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.24. CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR

This operation, to connect to other nodes in the graph, also has a pass-through input tensor, which is not operated on and is just passed along to the output tensor. This mandatory pass-through input tensor helps in determining the predecessor node after which the signal operation should be executed…

#### Attributes

- **`CUDNN_ATTR_OPERATION_SIGNAL_MODE`**：The signaling mode to use. CUDNN_TYPE_SIGNAL_MODE; Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_FLAGDESC`**：Flag tensor descriptor.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC`**：Output tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_VALUE`**：The scalar value to compare or update the flag variable with. CUDNN_TYPE_INT64 Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_XDESC`**：A pass-through input tensor to enable connecting this signal operation to other nodes in the graph. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENS…
- **`CUDNN_ATTR_OPERATION_SIGNAL_YDESC`**：The output tensor for the pass-through input tensor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.25. CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_OPERATIONGRAPH_HANDLE`**：A cuDNN handle. CUDNN_TYPE_HANDLE; one element. Required attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_OPS`**：Operation nodes to form the operation graph. CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_OPERATION_*_DESCRIPTOR(). Required attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT`**：The number of engines to support the operation graph. CUDNN_TYPE_INT64; one element. Read-only attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_ENGINE_SUPPORTED_COUNT`**：The number of engines that support the operation graph. CUDNN_TYPE_INT64; one element. Read-only attribute; placeholder only: currently not supported.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. For example: One of the backend descriptors in CUDNN_ATTR_OPERATIONGRAPH_OPS is not finalized. The value CUDNN_ATTR_OPERATIONGRAPH_HANDL…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. For example: The combination of operations of attribute CUDNN_ATTR_OPERATIONGRAPH_OPS is not supported.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.26. CUDNN_BACKEND_POINTWISE_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_POINTWISE_MODE`**：Mode of the pointwise operation. CUDNN_TYPE_POINTWISE_MODE; one element. Required attribute.
- **`CUDNN_ATTR_POINTWISE_MATH_PREC`**：The math precision of the computation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- **`CUDNN_ATTR_POINTWISE_NAN_PROPAGATION`**：Specifies a method by which to propagate NaNs. CUDNN_TYPE_NAN_PROPOGATION; one element. Required only for comparison based pointwise modes, like ReLU. Current support only includes…
- **`CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP`**：Sets the lower clip value for ReLU. If (value < lower_clip) value = lower_clip + lower_clip_slope * (value - lower_clip); CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. Default…
- **`CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP`**：Sets the upper clip value for ReLU. If (value > upper_clip) value = upper_clip; CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. Default value: Numeric limit max.
- **`CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE`**：Sets the lower clip slope value for ReLU. If (value < lower_clip) value = lower_clip + lower_clip_slope * (value - lower_clip); CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. D…
- **`CUDNN_ATTR_POINTWISE_ELU_ALPHA`**：Sets the alpha value for ELU. If (value < 0.0) value = alpha * (e^value - 1.0); CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. Default value: 1.0f.
- **`CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA`**：Sets the beta value for softplus. value = log (1 + e^(beta * value)) / beta CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. Default value: 1.0f
- **`CUDNN_ATTR_POINTWISE_SWISH_BETA`**：Sets the beta value for swish. value = value / (1 + e^(-beta * value)) CUDNN_TYPE_DOUBLE / CUDNN_TYPE_FLOAT; one element. Default value: 1.0f.
- **`CUDNN_ATTR_POINTWISE_AXIS`**：Sets the axis value for GEN_INDEX. The index will be generated for this axis. CUDNN_TYPE_INT64; one element. Default value: -1. Needs to lie between [0,input_dim_size-1]. For examp…

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.27. CUDNN_BACKEND_REDUCTION_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_REDUCTION_OPERATOR`**：The math operation used for the reduction operation. CUDNN_TYPE_REDUCTION_OPERATOR_TYPE; one element. Required attribute.
- **`CUDNN_ATTR_REDUCTION_COMP_TYPE`**：The compute precision used for the reduction operation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.

#### Finalization

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. Some possible causes are: CUDNN_ATTR_REDUCTION_OPERATOR is not set to either of CUDNN_REDUCE_TENSOR_ADD, CUDNN_REDUCE_TENSOR_MUL, CU…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.28. CUDNN_BACKEND_RESAMPLE_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_RESAMPLE_MODE`**：Specifies mode of resampling, for example, average pool, nearest-neighbor, etc. CUDNN_TYPE_RESAMPLE_MODE; one element. Default value is CUDNN_RESAMPLE_NEAREST.
- **`CUDNN_ATTR_RESAMPLE_COMP_TYPE`**：Compute data type for the resampling operator. CUDNN_TYPE_DATA_TYPE; one element. Default value is CUDNN_DATA_FLOAT.
- **`CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION`**：Specifies a method by which to propagate NaNs. CUDNN_TYPE_NAN_PROPAGATION; one element. Default value is CUDNN_NOT_PROPAGATE_NAN.
- **`CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS`**：Specifies the number of spatial dimensions to perform the resampling over. CUDNN_TYPE_INT64; one element. Required attribute.
- **`CUDNN_ATTR_RESAMPLE_PADDING_MODE`**：Specifies which values to use for padding. CUDNN_TYPE_PADDING_MODE; one element. Default value is CUDNN_ZERO_PAD.
- **`CUDNN_ATTR_RESAMPLE_STRIDES`**：Stride in each dimension for the kernel/filter. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- **`CUDNN_ATTR_RESAMPLE_PRE_PADDINGS`**：Padding added to the beginning of the input tensor in each dimension. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- **`CUDNN_ATTR_RESAMPLE_POST_PADDINGS`**：Padding added to the end of the input tensor in each dimension. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- **`CUDNN_ATTR_RESAMPLE_WINDOW_DIMS`**：Spatial dimensions of filter. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.

#### Finalization

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. Some possible causes are: An elemCount argument for setting CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_ATTR…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.29. CUDNN_BACKEND_RNG_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_RNG_DISTRIBUTION`**：The probability distribution used for the rng operation. CUDNN_TYPE_RNG_DISTRIBUTION; one element. Default value is CUDNN_RNG_DISTRIBUTION_BERNOULLI.
- **`CUDNN_ATTR_RNG_NORMAL_DIST_MEAN`**：The mean value for the normal distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL. CUDNN_TYPE_DOUBLE ; one element. Default value is -1.
- **`CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION`**：The standard deviation value for the normal distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL. CUDNN_TYPE_DOUBLE ; one element. Default value is -1.
- **`CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM`**：The maximum value for the range used in uniform distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_UNIFORM. CUDNN_TYPE_DOUBLE ; one element. Default value i…
- **`CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM`**：The minimum value for the range used in uniform distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_UNIFORM. CUDNN_TYPE_DOUBLE ; one element. Default value i…
- **`CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY`**：The probability of generating 1’s in the tensor, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_BERNOULLI. CUDNN_TYPE_DOUBLE ; one element. Default value is -1.

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. For example: If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL and the standard deviation supplied is negative. If CUDNN_AT…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.30. CUDNN_BACKEND_TENSOR_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_TENSOR_UNIQUE_ID`**：An integer that uniquely identifies the tensor. CUDNN_TYPE_INT64; one element. Required attribute.
- **`CUDNN_ATTR_TENSOR_DATA_TYPE`**：Data type of tensor. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- **`CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT`**：Byte alignment of pointers for this tensor. CUDNN_TYPE_INT64; one element. Required attribute.
- **`CUDNN_ATTR_TENSOR_DIMENSIONS`**：Tensor dimensions. CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_TENSOR_STRIDES`**：Tensor strides. CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements. Required attribute.
- **`CUDNN_ATTR_TENSOR_VECTOR_COUNT`**：Size of vectorization. CUDNN_TYPE_INT64; one element. Default value: 1
- **`CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION`**：Index of the vectorized dimension. CUDNN_TYPE_INT64; one element. Required to be set before finalization if CUDNN_ATTR_TENSOR_VECTOR_COUNT is set to a value different than its defa…
- **`CUDNN_ATTR_TENSOR_IS_VIRTUAL`**：Indicates whether the tensor is virtual. A virtual tensor is an intermediate tensor in the operation graph that exists in transient and not read from or written to in global device…
- **`CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC`**：A ragged tensor, that is, a tensor with nested variable length lists as inner dimensions, will have another tensor called the ragged offset descriptor that contains offsets in memo…

#### Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. For example: Any of the tensor dimensions or strides is not positive. The value of the tensor alignment attribute is not divisible by th…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. For example: The data type attribute is CUDNN_DATA_INT8x4, CUDNN_DATA_UINT8x4, or CUDNN_DATA_INT8x32. The data type attribute is CUD…
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### 9.3.31. CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR

#### Attributes

- **`CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS`**：A unique identifier of tensor for each data pointer. CUDNN_TYPE_INT64; zero of more elements. Required attribute.
- **`CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS`**：Tensor data device pointers. CUDNN_TYPE_VOID_PTR; zero or more elements. Required attribute.
- **`CUDNN_ATTR_VARIANT_PACK_INTERMEDIATES`**：Intermediate device pointers. CUDNN_TYPE_VOID_PTR; zero or more elements. Setting attribute unsupported. Placeholder for support to be added in a future version.
- **`CUDNN_ATTR_VARIANT_PACK_WORKSPACE`**：Workspace to device pointer. CUDNN_TYPE_VOID_PTR; one element. Required attribute.

#### Finalization

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

## 9.4. Use Cases

### 9.4.1. Setting Up An Operation Graph For A Grouped Convolution

- Create tensor descriptors.cudnnBackendDescriptor_t xDesc; cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &xDesc); cudnnDataType_t dtype = CUDNN_DATA_FLOAT; cudnnBack…
```c
cudnnBackendDescriptor_t xDesc;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &xDesc);

cudnnDataType_t dtype = CUDNN_DATA_FLOAT;
cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_DATA_TYPE,
                         CUDNN_TYPE_DATA_TYPE, 1, &dtype);

int64_t xDim[] = {n, g, c, d, h, w};
int64_t xStr[] = {g * c * d * h * w, c *d *h *w, d *h *w, h *w, w, 1};
int64_t xUi = 'x';
int64_t alignment = 4;

cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_DIMENSIONS,
                         CUDNN_TYPE_INT64, 6, xDim);

cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_STRIDES,
                         CUDNN_TYPE_INT64, 6, xStr);

cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_UNIQUE_ID,
                         CUDNN_TYPE_INT64, 1, &xUi);

cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,
                         CUDNN_TYPE_INT64, 1, &alignment);

cudnnBackendFinalize(xDesc);
```

- Repeat the above step for the convolution filter and output tensor descriptor. The six filter tensor dimensions are [g, k, c, t, r, s] and the six output tensor dimensions are [n,…
- image: [n, g*c, d, h, w]
- filter: [g*k, c, t, r, s]
- response: [n, g*k, o, p, q]
- Create, set, and finalize a convolution operator descriptor.cudnnBackendDescriptor_t cDesc; int64_t nbDims = 3; cudnnDataType_t compType = CUDNN_DATA_FLOAT; cudnnConvolutionMode_t…
```c
cudnnBackendDescriptor_t cDesc;
int64_t nbDims = 3;
cudnnDataType_t compType = CUDNN_DATA_FLOAT;
cudnnConvolutionMode_t mode = CUDNN_CONVOLUTION;
int64_t pad[] = {0, 0, 0};
int64_t filterStr[] = {1, 1, 1};
int64_t dilation[] = {1, 1, 1};

cudnnBackendCreateDescriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, &cDesc);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                         CUDNN_TYPE_INT64, 1, &nbDims);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                         CUDNN_TYPE_DATA_TYPE, 1, &compType);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                         CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                         CUDNN_TYPE_INT64, nbDims, pad);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                         CUDNN_TYPE_INT64, nbDims, pad);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_DILATIONS,
                         CUDNN_TYPE_INT64, nbDims, dilation);

cudnnBackendSetAttribute(cDesc, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                         CUDNN_TYPE_INT64, nbDims, filterStr);
...
```

- Create, set, and finalize a convolution forward operation descriptor.cudnnBackendDescriptor_t fprop; float alpha = 1.0; float beta = 0.5; cudnnBackendCreateDescriptor(CUDNN_BACKEND…
```c
cudnnBackendDescriptor_t fprop;
float alpha = 1.0;
float beta = 0.5;

cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
                   &fprop);
cudnnBackendSetAttribute(fprop, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &xDesc);
cudnnBackendSetAttribute(fprop, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &wDesc);
cudnnBackendSetAttribute(fprop, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &yDesc);
cudnnBackendSetAttribute(fprop,
CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cDesc);

cudnnBackendSetAttribute(fprop, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                         CUDNN_TYPE_FLOAT, 1, &alpha);
cudnnBackendSetAttribute(fprop, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,
                         CUDNN_TYPE_FLOAT, 1, &beta);

cudnnBackendFinalize(fprop);
```

- Create, set, and finalize an operation graph descriptor.cudnnBackendDescriptor_t op_graph; cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &op_graph); cudnnBa…
```c
cudnnBackendDescriptor_t op_graph;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &op_graph);
cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &fprop);
cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                         CUDNN_TYPE_HANDLE, 1, &handle);
cudnnBackendFinalize(op_graph);
```

### 9.4.2. Setting Up An Engine Configuration

- Create, set, and finalize an engine descriptor.cudnnBackendDescriptor_t engine; cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine); cudnnBackendSetAttribute(eng…
```c
cudnnBackendDescriptor_t engine;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine);
cudnnBackendSetAttribute(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op_graph);
int64_t gidx = 0;
cudnnBackendSetAttribute(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                         CUDNN_TYPE_INT64, 1, &gidx);
cudnnBackendFinalize(engine);
```

- Create, set, and finalize an engine config descriptor.cudnnBackendDescriptor_t engcfg; cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engcfg); cudnnBackendSetAtt…
```c
cudnnBackendDescriptor_t engcfg;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engcfg);
cudnnBackendSetAttribute(engcfg, CUDNN_ATTR_ENGINECFG_ENGINE,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
cudnnBackendFinalize(engcfg);
```

### 9.4.3. Setting Up And Executing A Plan

- Create, set, and finalize an execution plan descriptor. Obtain workspace size to allocate.cudnnBackendDescriptor_t plan; cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_D…
```c
cudnnBackendDescriptor_t plan;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan);
cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle);
cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                         CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engcfg);
cudnnBackendFinalize(plan);

int64_t workspaceSize;
cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                         CUDNN_TYPE_INT64, 1, NULL, &workspaceSize);
```

- Create, set and finalize a variant pack descriptor.void *dev_ptrs[3] = {xData, wData, yData}; // device pointer int64_t uids[3] = {'x', 'w', 'y'}; void *workspace; cudnnBackendDesc…
```c
void *dev_ptrs[3] = {xData, wData, yData}; // device pointer
int64_t uids[3] = {'x', 'w', 'y'};
void *workspace;

cudnnBackendDescriptor_t varpack;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &varpack);
cudnnBackendSetAttribute(varpack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                         CUDNN_TYPE_VOID_PTR, 3, dev_ptrs);
cudnnBackendSetAttribute(varpack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                         CUDNN_TYPE_INT64, 3, uids);
cudnnBackendSetAttribute(varpack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                         CUDNN_TYPE_VOID_PTR, 1, &workspace);
cudnnBackendFinalize(varpack);
```

- Execute the plan with a variant pack.cudnnBackendExecute(handle, plan, varpack);
```c
cudnnBackendExecute(handle, plan, varpack);
```


---
上一章：[[cuDNN897-API-Ch08-AdvTrain]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch10-Notices]]
