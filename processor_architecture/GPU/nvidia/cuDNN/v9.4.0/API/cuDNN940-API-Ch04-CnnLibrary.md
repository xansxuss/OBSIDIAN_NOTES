---
title: cuDNN 9.4.0 API Reference 04 - cudnn_cnn Library（第 1/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-cnn-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 4 篇：cudnn_cnn Library（第 1/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 4. cudnn_cnn Library（第 1/3 部分）

> 官方頁面：API Reference › cudnn_cnn Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## Data Type References

These are the data type references in the cudnn_cnn library.

### Struct Types

These are the struct types in the cudnn_cnn library.

#### cudnnConvolutionBwdDataAlgoPerf_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnConvolutionBwdDataAlgoPerf_t is a structure containing performance results returned by cudnnFindConvolutionBackwardDataAlgorithm() or heuristic results returned by cudnnGetConvolutionBackwardDataAlgorithm_v7().

Data Members

- **`cudnnConvolutionBwdDataAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionBackwardData(), this status will represent that error. Otherwise, this status will be the return status of cudnnConvolutionBackwardData(). CUDNN_STATUS_ALLOC_F…
- CUDNN_STATUS_ALLOC_FAILED if any error occurred during workspace allocation or if the provided workspace is insufficient.
- CUDNN_STATUS_INTERNAL_ERROR if any error occurred during timing calculations or workspace deallocation.
- Otherwise, this will be the return status of cudnnConvolutionBackwardData().
- **`float time`**：The execution time of cudnnConvolutionBackwardData() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

#### cudnnConvolutionBwdFilterAlgoPerf_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnConvolutionBwdFilterAlgoPerf_t is a structure containing performance results returned by cudnnFindConvolutionBackwardFilterAlgorithm() or heuristic results returned by cudnnGetConvolutionBackwardFilterAlgorithm_v7().

Data Members

- **`cudnnConvolutionBwdFilterAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionBackwardFilter(), this status will represent that error. Otherwise, this status will be the return status of cudnnConvolutionBackwardFilter(). CUDNN_STATUS_ALL…
- CUDNN_STATUS_ALLOC_FAILED if any error occurred during workspace allocation or if the provided workspace is insufficient.
- CUDNN_STATUS_INTERNAL_ERROR if any error occurred during timing calculations or workspace deallocation.
- Otherwise, this will be the return status of cudnnConvolutionBackwardFilter().
- **`float time`**：The execution time of cudnnConvolutionBackwardFilter() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

#### cudnnConvolutionFwdAlgoPerf_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnConvolutionFwdAlgoPerf_t is a structure containing performance results returned by cudnnFindConvolutionForwardAlgorithm() or heuristic results returned by cudnnGetConvolutionForwardAlgorithm_v7().

Data Members

- **`cudnnConvolutionFwdAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionForward(), this status will represent that error. Otherwise, this status will be the return status of cudnnConvolutionForward(). CUDNN_STATUS_ALLOC_FAILED if a…
- CUDNN_STATUS_ALLOC_FAILED if any error occurred during workspace allocation or if the provided workspace is insufficient.
- CUDNN_STATUS_INTERNAL_ERROR if any error occurred during timing calculations or workspace deallocation.
- Otherwise, this will be the return status of cudnnConvolutionForward().
- **`float time`**：The execution time of cudnnConvolutionForward() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

### Pointer To Opaque Struct Types

These are the pointers to the opaque struct types in the cudnn_cnn library.

#### cudnnConvolutionDescriptor_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnConvolutionDescriptor_t is a pointer to an opaque structure holding the description of a convolution operation. cudnnCreateConvolutionDescriptor() is used to create one instance, and cudnnSetConvolutionNdDescriptor() or cudnnSetConvolution2dDescriptor() must be used to initialize this instance.

#### cudnnFusedOpsConstParamPack_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnFusedOpsConstParamPack_t is a pointer to an opaque structure holding the description of the cudnnFusedOps constant parameters. Use the function cudnnCreateFusedOpsConstParamPack() to create one instance of this structure, and the function cudnnDestroyFusedOpsConstParamPack() to destroy a previously-created descriptor.

#### cudnnFusedOpsPlan_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnFusedOpsPlan_t is a pointer to an opaque structure holding the description of the cudnnFusedOpsPlan. This descriptor contains the plan information, including the problem type and size, which kernels should be run, and the internal workspace partition. Use the function cudnnCreateFusedOpsPlan() to create one instance of this structure, and the function cudnnDestroyFusedOpsP…

#### cudnnFusedOpsVariantParamPack_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnFusedOpsVariantParamPack_t is a pointer to an opaque structure holding the description of the cudnnFusedOps variant parameters. Use the function cudnnCreateFusedOpsVariantParamPack() to create one instance of this structure, and the function cudnnDestroyFusedOpsVariantParamPack() to destroy a previously-created descriptor.

### Enumeration Types

These are the enumeration types in the cudnn_cnn library.

#### cudnnFusedOps_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

The cudnnFusedOps_t type is an enumerated type to select a specific sequence of computations to perform in the fused operations.

Members and Descriptions

- **`CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS = 0`**：On a per-channel basis, it performs these operations in this order: scale, add bias, activation, convolution, and generate batchNorm statistics.
- **`CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD = 1`**：On a per-channel basis, it performs these operations in this order: scale, add bias, activation, convolution backward weights, and generate batchNorm statistics.
- **`CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING = 2`**：Computes the equivalent scale and bias from ySum, ySqSum, learned scale, and bias. Optionally, update running statistics and generate saved stats.
- **`CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE = 3`**：Computes the equivalent scale and bias from the learned running statistics and the learned scale and bias.
- **`CUDNN_FUSED_CONV_SCALE_BIAS_ADD_ACTIVATION = 4`**：On a per-channel basis, performs these operations in this order: convolution, scale, add bias, element-wise addition with another tensor, and activation.
- **`CUDNN_FUSED_SCALE_BIAS_ADD_ACTIVATION_GEN_BITMASK = 5`**：On a per-channel basis, performs these operations in this order: scale and bias on one tensor, scale and bias on a second tensor, element-wise addition of these two tensors, and on the resulting tensor performs activation and generates acti…
- **`CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM = 6`**：On a per-channel basis, performs these operations in this order: backward activation, fork (meaning, write out gradient for the residual branch), and backward batch norm.

#### cudnnFusedOpsConstParamLabel_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

The cudnnFusedOpsConstParamLabel_t is an enumerated type for the selection of the type of the cudnnFusedOps descriptor. For more information, refer to cudnnSetFusedOpsConstParamPackAttribute().

```c
typedef enum {
    CUDNN_PARAM_XDESC                          = 0,
    CUDNN_PARAM_XDATA_PLACEHOLDER              = 1,
    CUDNN_PARAM_BN_MODE                        = 2,
    CUDNN_PARAM_BN_EQSCALEBIAS_DESC            = 3,
    CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER         = 4,
    CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER          = 5,
    CUDNN_PARAM_ACTIVATION_DESC                = 6,
    CUDNN_PARAM_CONV_DESC                      = 7,
    CUDNN_PARAM_WDESC                          = 8,
    CUDNN_PARAM_WDATA_PLACEHOLDER              = 9,
    CUDNN_PARAM_DWDESC                         = 10,
    CUDNN_PARAM_DWDATA_PLACEHOLDER             = 11,
    CUDNN_PARAM_YDESC                          = 12,
    CUDNN_PARAM_YDATA_PLACEHOLDER              = 13,
    CUDNN_PARAM_DYDESC                         = 14,
    CUDNN_PARAM_DYDATA_PLACEHOLDER             = 15,
    CUDNN_PARAM_YSTATS_DESC                    = 16,
    CUDNN_PARAM_YSUM_PLACEHOLDER               = 17,
    CUDNN_PARAM_YSQSUM_PLACEHOLDER             = 18,
    CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC      = 19,
    CUDNN_PARAM_BN_SCALE_PLACEHOLDER           = 20,
    CUDNN_PARAM_BN_BIAS_PLACEHOLDER            = 21,
    CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER      = 22,
...
```

| Short-Form Used | Stands For |
|---|---|
| Setter | cudnnSetFusedOpsConstParamPackAttribute() |
| Getter | cudnnGetFusedOpsConstParamPackAttribute() |
| X_PointerPlaceHolder_t | cudnnFusedOpsPointerPlaceHolder_t |
| X_ prefix in the Attribute Key column | Stands for CUDNN_PARAM_ in the enumerator name. |

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
|---|---|---|---|
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the x (input) tensor. | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the batchNorm equivalent scale and bias tensors. The shapes must ma… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of 7.6.0, only activation modes of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDENTITY are… | NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_WDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout and datatype of the w (filter) tensor. | NULL |
| X_WDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether w (filter) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the y (output) tensor. | NULL |
| X_YDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether y (output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YSTATS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the sum of y and sum of y square tensors. The shapes need to match t… | NULL |
| X_YSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If set to C… | CUDNN_PTR_NULL |
| X_YSQSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y square pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If s… | CUDNN_PTR_NULL |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
As of cuDNN 7.6.0, if the following conditions in the table are met, then the fully fused fast path will be triggered. Otherwise, a slower partially fused path will be triggered.

| Parameter | Condition |
|---|---|
| Device compute capability | Needs to be one of 7.0, 7.2, or 7.5. |
| CUDNN_PARAM_XDESC CUDNN_PARAM_XDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED Tensor C dimens… |
| CUDNN_PARAM_BN_EQSCALEBIAS_DESC CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER | If either one of scale and bias operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xCx1x1 Datatype is CUDNN_D… |
| CUDNN_PARAM_CONV_DESC CUDNN_PARAM_WDESC CUDNN_PARAM_WDATA_PLACEHOLDER | Convolution descriptors mode needs to be CUDNN_CROSS_CORRELATION. Convolution descriptors dataType needs to be CUDNN_DATA_FLOAT. C… |
| CUDNN_PARAM_YDESC CUDNN_PARAM_YDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED |
| CUDNN_PARAM_YSTATS_DESC CUDNN_PARAM_YSUM_PLACEHOLDER CUDNN_PARAM_YSQSUM_PLACEHOLDER | If the generate statistics operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xKx1x1 Datatype is CUDNN_DATA_F… |

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
|---|---|---|---|
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the x (input) tensor. | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the batchNorm equivalent scale and bias tensors. The shapes must ma… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of 7.6.0, only activation modes of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDENTITY are… | NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_DWDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout and datatype of the dw (filter gradient output) tensor. | NULL |
| X_DWDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether dw (filter gradient output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointe… | CUDNN_PTR_NULL |
| X_DYDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the dy (gradient input) tensor. | NULL |
| X_DYDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether dy (gradient input) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
As of cuDNN 7.6.0, if the following conditions in the table are met, then the fully fused fast path will be triggered. Otherwise, a slower partially fused path will be triggered.

| Parameter | Condition |
|---|---|
| Device compute capability | Needs to be one of 7.0, 7.2, or 7.5. |
| CUDNN_PARAM_XDESC CUDNN_PARAM_XDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED Tensor C dimens… |
| CUDNN_PARAM_BN_EQSCALEBIAS_DESC CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER | If either one of scale and bias operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xCx1x1 Datatype is CUDNN_D… |
| CUDNN_PARAM_CONV_DESC CUDNN_PARAM_DWDESC CUDNN_PARAM_DWDATA_PLACEHOLDER | Convolution descriptors mode needs to be CUDNN_CROSS_CORRELATION. Convolution descriptors dataType needs to be CUDNN_DATA_FLOAT. C… |
| CUDNN_PARAM_DYDESC CUDNN_PARAM_DYDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED |

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
|---|---|---|---|
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_YSTATS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and data type of the sum of y and sum of y square tensors. The shapes need to match… | NULL |
| X_YSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YSQSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y square pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_SCALEBIAS_MEANVAR_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | A common tensor descriptor describing the size, layout, and data type of the batchNorm trained scale, bias, and statistics tensors… | NULL |
| X_BN_SCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer align… | CUDNN_PTR_NULL |
| X_BN_BIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_SAVED_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm saved mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignmen… | CUDNN_PTR_NULL |
| X_BN_SAVED_INVSTD_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm saved inverse standard deviation pointer in the VariantParamPack will be NULL, or if not, user pro… | CUDNN_PTR_NULL |
| X_BN_RUNNING_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_VAR_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running variance pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and data type of the batchNorm equivalent scale and bias tensors. The shapes need t… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
|---|---|---|---|
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias, and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_SCALEBIAS_MEANVAR_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | A common tensor descriptor describing the size, layout, and data type of the batchNorm trained scale, bias, and statistics tensors… | NULL |
| X_BN_SCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer align… | CUDNN_PTR_NULL |
| X_BN_BIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_VAR_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running variance pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and data type of the batchNorm equivalent scale and bias tensors. The shapes need t… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm saved mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignmen… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer ali… | CUDNN_PTR_NULL |

The following operation performs the computation, where \(*\) denotes convolution operator: \(y=\alpha_{1}\left( w*x \right)+\alpha_{2}z+b\)

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
|---|---|---|---|
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and data type of the x (input) tensor. | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_WDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout, and data type of the w (filter) tensor. | NULL |
| X_WDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether w (filter) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout, and data type of the \(\alpha_{1}\) scale and bias tensors. The tensor should have… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm equivalent scale or \(\alpha_{1}\) tensor pointer in the VariantParamPack will be NULL, or if not, use… | CUDNN_PTR_NULL |
| X_ZDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and data type of the z tensor. If unset, then z scale-add term becomes a NOP. | NULL |
| CUDNN_PARAM_ZDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether z tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If set to C… | CUDNN_PTR_NULL |
| CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout, and data type of the \(\alpha_{2}\) tensor. If set to NULL then scaling for input z… | NULLPTR |
| CUDNN_PARAM_BN_Z_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchNorm z equivalent scaling pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of 7.6.0, only activation modes of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDENTITY are… | NULL |
| X_YDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout, and data type of the y (output) tensor. | NULL |
| X_YDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether y (output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |

#### cudnnFusedOpsPointerPlaceHolder_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

cudnnFusedOpsPointerPlaceHolder_t is an enumerated type used to select the alignment type of the cudnnFusedOps descriptor pointer.

Members and Descriptions

- **`CUDNN_PTR_NULL = 0`**：Indicates that the pointer to the tensor in the variantPack will be NULL.
- **`CUDNN_PTR_ELEM_ALIGNED = 1`**：Indicates that the pointer to the tensor in the variantPack will not be NULL, and will have element alignment.
- **`CUDNN_PTR_16B_ALIGNED = 2`**：Indicates that the pointer to the tensor in the variantPack will not be NULL, and will have 16 byte alignment.

#### cudnnFusedOpsVariantParamLabel_t

This enumerated type is deprecated and is currently only used by deprecated APIs. Consider using replacements for the deprecated APIs that use this enumerated type.

The cudnnFusedOpsVariantParamLabel_t is an enumerated type that is used to set the buffer pointers. These buffer pointers can be changed in each iteration.

```c
typedef enum {
    CUDNN_PTR_XDATA                              = 0,
    CUDNN_PTR_BN_EQSCALE                         = 1,
    CUDNN_PTR_BN_EQBIAS                          = 2,
    CUDNN_PTR_WDATA                              = 3,
    CUDNN_PTR_DWDATA                             = 4,
    CUDNN_PTR_YDATA                              = 5,
    CUDNN_PTR_DYDATA                             = 6,
    CUDNN_PTR_YSUM                               = 7,
    CUDNN_PTR_YSQSUM                             = 8,
    CUDNN_PTR_WORKSPACE                          = 9,
    CUDNN_PTR_BN_SCALE                           = 10,
    CUDNN_PTR_BN_BIAS                            = 11,
    CUDNN_PTR_BN_SAVED_MEAN                      = 12,
    CUDNN_PTR_BN_SAVED_INVSTD                    = 13,
    CUDNN_PTR_BN_RUNNING_MEAN                    = 14,
    CUDNN_PTR_BN_RUNNING_VAR                     = 15,
    CUDNN_PTR_ZDATA                              = 16,
    CUDNN_PTR_BN_Z_EQSCALE                       = 17,
    CUDNN_PTR_BN_Z_EQBIAS                        = 18,
    CUDNN_PTR_ACTIVATION_BITMASK                 = 19,
    CUDNN_PTR_DXDATA                             = 20,
    CUDNN_PTR_DZDATA                             = 21,
    CUDNN_PTR_BN_DSCALE                          = 22,
...
```

| Short-Form Used | Stands For |
|---|---|
| Setter | cudnnSetFusedOpsVariantParamPackAttribute() |
| Getter | cudnnGetFusedOpsVariantParamPackAttribute() |
| X_ prefix in the Attribute Key column | Stands for CUDNN_PTR_ or CUDNN_SCALAR_ in the enumerator name. |

| Attribute Key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
|---|---|---|---|---|
| X_XDATA | void * | input | Pointer to x (input) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to batchNorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | input | Pointer to batchNorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_WDATA | void * | input | Pointer to w (filter) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute *. | NULL |
| X_YDATA | void * | input | Pointer to y (output) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_YSUM | void * | input | Pointer to sum of y tensor on device, need to agree with previously set CUDNN_PARAM_YSUM_PLACEHOLDER attribute *. | NULL |
| X_YSQSUM | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_YSQSUM_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
| Attribute Key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
|---|---|---|---|---|
| X_XDATA | void * | input | Pointer to x (input) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to batchNorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | input | Pointer to batchNorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_DWDATA | void * | output | Pointer to dw (filter gradient output) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute… | NULL |
| X_DYDATA | void * | input | Pointer to dy (gradient input) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
| Attribute Key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
|---|---|---|---|---|
| X_YSUM | void * | input | Pointer to sum of y tensor on device, need to agree with previously set CUDNN_PARAM_YSUM_PLACEHOLDER attribute *. | NULL |
| X_YSQSUM | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_YSQSUM_PLACEHOLDER attribute *. | NULL |
| X_BN_SCALE | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SCALE_PLACEHOLDER attribute *. | NULL |
| X_BN_BIAS | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_BIAS_PLACEHOLDER attribute *. | NULL |
| X_BN_SAVED_MEAN | void * | output | Pointer to sum of y square tensor on device, need to agree with previously se CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER attribute *. | NULL |
| X_BN_SAVED_INVSTD | void * | output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_MEAN | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_VAR | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | output | Pointer to batchNorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | output | Pointer to batchNorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_INT64_T_BN_ACCUMULATION_COUNT | int64_t * | input | Pointer to a scalar value in int64_t on host memory. This value should describe the number of tensor elements accumulated in the s… | 0 |
| X_DOUBLE_BN_EXP_AVG_FACTOR | double * | input | Pointer to a scalar value in double on host memory. Factor used in the moving average computation. Refer to exponentialAverageFact… | 0.0 |
| X_DOUBLE_BN_EPSILON | double * | input | Pointer to a scalar value in double on host memory. A conditioning constant used in the batch normalization formula. Its value sho… | 0.0 |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
| Attribute Key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
|---|---|---|---|---|
| X_BN_SCALE | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SCALE_PLACEHOLDER attribute *. | NULL |
| X_BN_BIAS | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_BIAS_PLACEHOLDER attribute *. | NULL |
| X_BN_RUNNING_MEAN | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_VAR | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | output | Pointer to batchNorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | output | Pointer to batchNorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_DOUBLE_BN_EPSILON | double * | input | Pointer to a scalar value in double on host memory. A conditioning constant used in the batch normalization formula. Its value sho… | 0.0 |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…
| Attribute Key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
|---|---|---|---|---|
| X_XDATA | void * | input | Pointer to x (image) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_WDATA | void * | input | Pointer to w (filter) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to alpha1 or batchNorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHO… | NULL |
| X_ZDATA | void * | input | Pointer to z tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_Z_EQBIAS | void * | input | Pointer to batchNorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_Z_EQBIAS_PLACEHOLDER attri… | NULL |
| X_YDATA | void * | output | Pointer to y (output) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

Note

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NULL and need to be at least element-aligned or 16 bytes-aligne…

## API Functions

These are the API functions in the cudnn_cnn library.

### cudnnCnnVersionCheck()

Cross-library version checker. Each sublibrary has a version checker that checks whether its own version matches that of its dependencies.

Returns

- **`CUDNN_STATUS_SUCCESS`**：The version check passed.
- **`CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`**：The versions are inconsistent.

### cudnnConvolutionBackwardBias()

This function has been deprecated in cuDNN 9.0.

This function computes the convolution function gradient with respect to the bias, which is the sum of every element belonging to the same feature map across all of the images of the input tensor. Therefore, the number of elements produced is equal to the number of features maps of the input tensor.

```c
cudnnStatus_t cudnnConvolutionBackwardBias(
    cudnnHandle_t                    handle,
    const void                      *alpha,
    const cudnnTensorDescriptor_t    dyDesc,
    const void                      *dy,
    const void                      *beta,
    const cudnnTensorDescriptor_t    dbDesc,
    void                            *db)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`dyDesc`**：Input. Handle to the previously initialized input tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`dbDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`db`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dbDesc.
Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters n, height, or width of the output tensor is not 1. The numbers of feature maps of the input tensor and output tensor differ. The dataType of the two tensor descriptors…
- One of the parameters n, height, or width of the output tensor is not 1.
- The numbers of feature maps of the input tensor and output tensor differ.
- The dataType of the two tensor descriptors is different.

### cudnnConvolutionBackwardData()

This function has been deprecated in cuDNN 9.0.

This function computes the convolution data gradient of the tensor dy, where y is the output of the forward convolution in cudnnConvolutionForward(). It uses the specified algo, and returns the results in the output tensor dx. Scaling factors alpha and beta can be used to scale the computed result or accumulate with the current dx.

```c
cudnnStatus_t cudnnConvolutionBackwardData(
    cudnnHandle_t                       handle,
    const void                         *alpha,
    const cudnnFilterDescriptor_t       wDesc,
    const void                         *w,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                         *dy,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionBwdDataAlgo_t       algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *beta,
    const cudnnTensorDescriptor_t       dxDesc,
    void                               *dx)
```

Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*priorDstValue For more information, refer to Scaling Parameters.
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`wDesc`**：Input. Handle to a previously initialized filter descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`w`**：Input. Data pointer to GPU memory associated with the filter descriptor wDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the input differential tensor descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which backward data convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionBwdDataAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL.
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`dxDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`dx`**：Input/Output. Data pointer to GPU memory associated with the output tensor descriptor dxDesc that carries the result.
Supported Configurations

This function supports the following combinations of data types for wDesc, dyDesc, convDesc, and dxDesc.

| Data Type Configurations | wDesc, dyDesc, and dxDesc Data Type | convDesc Data Type |
|---|---|---|
| TRUE_HALF_CONFIG (only supported on architectures with true FP16 support, meaning, compute capability 5.3 and later) | CUDNN_DATA_HALF | CUDNN_DATA_HALF |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |

Supported Algorithms

Specifying a separate algorithm can cause changes in performance, support and computation determinism. Refer to the following list of algorithm options, and their respective supported parameters and deterministic behavior.

The table below shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

For brevity, the short-form versions followed by > are used in the table below:

- CUDNN_CONVOLUTION_BWD_DATA_ALGO_0 > _ALGO_0
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_1 > _ALGO_1
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT > _FFT
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING > _FFT_TILING
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD > _WINOGRAD
- CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED > _WINOGRAD_NONFUSED
- CUDNN_TENSOR_NCHW > _NCHW
- CUDNN_TENSOR_NHWC > _NHWC
- CUDNN_TENSOR_NCHW_VECT_C > _NCHW_VECT_C
| Algo Name | Deterministic | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 _ALGO_1 |  | NHWC HWC-packed | NHWC HWC-packed | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG |  |

| Algo Name | Deterministic | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 | No | NCHW CHW-packed | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | NCHW CHW-packed | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT | Yes | NCHW CHW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 dxDesc feature map height + 2 * convDesc zero-padding… |
| _FFT_TILING | Yes | NCHW CHW-packed | NCHW HW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG is also supported when the task can be handled by 1D FFT, meaning, one of the filter… | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 When neither of wDesc filter dimension is 1, the filte… |
| _WINOGRAD | Yes | NCHW CHW-packed | All except _NCHW_VECT_C | PSEUDO_HALF_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |
| _WINOGRAD_NONFUSED | Yes | NCHW CHW-packed | All except _NCHW_VECT_C | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |

| Algo Name (3D Convolutions) | Deterministic | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_0 | Yes | NCDHW CDHW-packed | All except _NCDHW_VECT_C | PSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | NCDHW CDHW-packed | NCDHW CDHW-packed | TRUE_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT_TILING | Yes | NCDHW CDHW-packed | NCDHW DHW-packed | PSEUDO_HALF_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 wDesc filter height must equal 16 or less wDesc filter… |

| Algo Name (3D Convolutions) | Deterministic | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
|---|---|---|---|---|---|
| _ALGO_1 | Yes | NDHWC DHWC-packed | NDHWC DHWC-packed | TRUE_HALF_CONFIG PSEUDO_HALF_CONFIG PESUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: Greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, dyDesc, wDesc, convDesc, dxDesc, dy, w, dx, alpha, and beta wDesc and dyDesc have a non-matching number of dimensions wDesc and dxDesc have a n…
- At least one of the following is NULL: handle, dyDesc, wDesc, convDesc, dxDesc, dy, w, dx, alpha, and beta
- wDesc and dyDesc have a non-matching number of dimensions
- wDesc and dxDesc have a non-matching number of dimensions
- wDesc has fewer than three number of dimensions
- wDesc, dxDesc, and dyDesc have a non-matching data type
- wDesc and dxDesc have a non-matching number of input feature maps per image (or group in case of grouped convolutions)
- dyDesc spatial sizes do not match with the expected size as determined by cudnnGetConvolutionNdForwardOutputDim()
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: dyDesc or dxDesc have a negative tensor striding dyDesc, wDesc, or dxDesc has a number of dimensions that is not 4 or 5 The chosen algo does not support the parameters provided; refer to the…
- dyDesc or dxDesc have a negative tensor striding
- dyDesc, wDesc, or dxDesc has a number of dimensions that is not 4 or 5
- The chosen algo does not support the parameters provided; refer to the above tables for an exhaustive list of parameters that support each algo.
- dyDesc or wDesc indicate an output channel count that isn’t a multiple of group count (if group count has been set in convDesc)
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture binding of texture object creation associated with the filter data or the input differential tensor data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

---
上一篇：[[cuDNN940-API-Ch03-OpsLibrary-P4]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch04-CnnLibrary-P2]]
