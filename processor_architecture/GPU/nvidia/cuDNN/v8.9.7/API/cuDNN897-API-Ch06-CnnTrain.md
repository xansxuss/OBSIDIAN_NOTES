---
title: cuDNN 8.9.7 API Reference Ch06 - cudnn_cnn_train.so Library
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 6 章：cudnn_cnn_train.so Library
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 6 章 cudnn_cnn_train.so Library

> 官方章節：6. cudnn_cnn_train.so Library

- `cudnn_cnn_train.so`：卷積反向（backward data／filter）、相關演算法與 workspace。

## 官方內容（節錄）
For the backend data and descriptor types, refer to the cuDNN Backend API section.

## 6.1. Data Type References

### 6.1.1. Pointer To Opaque Struct Types

#### 6.1.1.1. cudnnFusedOpsConstParamPack_t

#### 6.1.1.2. cudnnFusedOpsPlan_t

#### 6.1.1.3. cudnnFusedOpsVariantParamPack_t

### 6.1.2. Struct Types

#### 6.1.2.1. cudnnConvolutionBwdFilterAlgoPerf_t

##### Data Members

- **`cudnnConvolutionBwdFilterAlgo_t algo`**：The algorithm runs to obtain the associated performance metrics.
- **`cudnnStatus_t status`**：If any error occurs during the workspace allocation or timing of cudnnConvolutionBackwardFilter(), this status will represent that error. Otherwise, this status will be the return…
- **`float time`**：The execution time of cudnnConvolutionBackwardFilter() (in milliseconds).
- **`size_t memory`**：The workspace size (in bytes).
- **`cudnnDeterminism_t determinism`**：The determinism of the algorithm.
- **`cudnnMathType_t mathType`**：The math type provided to the algorithm.
- **`int reserved[3]`**：Reserved space for future properties.

### 6.1.3. Enumeration Types

#### 6.1.3.1. cudnnFusedOps_t

##### Members and Descriptions

- **`CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS = 0`**：On a per-channel basis, it performs these operations in this order: scale, add bias, activation, convolution, and generate batchnorm statistics. Figure 2. Operations Per Channel Fo…
- **`CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD = 1`**：On a per-channel basis, it performs these operations in this order: scale, add bias, activation, convolution backward weights, and generate batchnorm statistics.
- **`CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING = 2`**：Computes the equivalent scale and bias from ySum, ySqSum and learned scale, bias. Optionally, update running statistics and generate saved stats.
- **`CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE = 3`**：Computes the equivalent scale and bias from the learned running statistics and the learned scale, bias.
- **`CUDNN_FUSED_CONV_SCALE_BIAS_ADD_ACTIVATION = 4`**：On a per-channel basis, performs these operations in this order: convolution, scale, add bias, element-wise addition with another tensor, and activation.
- **`CUDNN_FUSED_SCALE_BIAS_ADD_ACTIVATION_GEN_BITMASK = 5`**：On a per-channel basis, performs these operations in this order: scale and bias on one tensor, scale and bias on a second tensor, element-wise addition of these two tensors, and on…
- **`CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM = 6`**：On a per-channel basis, performs these operations in this order: backward activation, fork (meaning, write out gradient for the residual branch), and backward batch norm.

#### 6.1.3.2. cudnnFusedOpsConstParamLabel_t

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
	CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER    = 23,
	CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER    = 24,
	CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER     = 25,
	CUDNN_PARAM_ZDESC                          = 26,
	CUDNN_PARAM_ZDATA_PLACEHOLDER              = 27,
	CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC          = 28,
...
```

| Short Form Used | Stands For |
|---|---|
| Setter | cudnnSetFusedOpsConstParamPackAttribute() |
| Getter | cudnnGetFusedOpsConstParamPackAttribute() |
| X_PointerPlaceHolder_t | cudnnFusedOpsPointerPlaceHolder_t |
| X_ prefix in the Attribute column | Stands for CUDNN_PARAM_ in the enumerator name |

| For the attribute CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS in cudnnFusedOpsConstParamLabel_t |  |  |  |
|---|---|---|---|
| Attribute | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the x (input) tensor. | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout, and datatype of the batchNorm equivalent scale and bias tensors. The shapes must ma… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of cuDNN 7.6.0, only activation modes of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDENTIT… | NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_WDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout and datatype of the w (filter) tensor. | NULL |
| X_WDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether w (filter) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the y (output) tensor. | NULL |
| X_YDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether y (output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YSTATS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the sum of y and sum of y square tensors. The shapes need to match t… | NULL |
| X_YSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If set to C… | CUDNN_PTR_NULL |
| X_YSQSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y square pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If s… | CUDNN_PTR_NULL |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| Parameter | Condition |
|---|---|
| Device compute capability | Need to be one of 7.0, 7.2 or 7.5. |
| CUDNN_PARAM_XDESCCUDNN_PARAM_XDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED Tensor’s C dime… |
| CUDNN_PARAM_BN_EQSCALEBIAS_DESCCUDNN_PARAM_BN_EQSCALE_PLACEHOLDER CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER | If either one of scale and bias operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xCx1x1 Datatype is CUDNN_D… |
| CUDNN_PARAM_CONV_DESCCUDNN_PARAM_WDESC CUDNN_PARAM_WDATA_PLACEHOLDER | Convolution descriptor’s mode needs to be CUDNN_CROSS_CORRELATION. Convolution descriptor’s dataType needs to be CUDNN_DATA_FLOAT.… |
| CUDNN_PARAM_YDESCCUDNN_PARAM_YDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED |
| CUDNN_PARAM_YSTATS_DESCCUDNN_PARAM_YSUM_PLACEHOLDER CUDNN_PARAM_YSQSUM_PLACEHOLDER | If the generate statistics operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xKx1x1 Datatype is CUDNN_DATA_F… |

| For the attribute CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD in cudnnFusedOpsConstParamLabel_t |  |  |  |
|---|---|---|---|
| Attribute | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout and datatype of the x (input) tensor | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout and datatype of the batchNorm equivalent scale and bias tensors. The shapes must mat… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of cuDNN 7.6.0, only the activation mode of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDEN… | NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_DWDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout and datatype of the dw (filter gradient output) tensor. | NULL |
| X_DWDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether dw (filter gradient output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointe… | CUDNN_PTR_NULL |
| X_DYDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the dy (gradient input) tensor. | NULL |
| X_DYDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether dy (gradient input) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| Parameter | Condition |
|---|---|
| Device compute capability | Needs to be one of 7.0, 7.2 or 7.5. |
| CUDNN_PARAM_XDESCCUDNN_PARAM_XDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED Tensor’s C dime… |
| CUDNN_PARAM_BN_EQSCALEBIAS_DESCCUDNN_PARAM_BN_EQSCALE_PLACEHOLDER CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER | If either one of scale and bias operation is not turned into a NOP: Tensor is 4 dimensional with shape 1xCx1x1 Datatype is CUDNN_D… |
| CUDNN_PARAM_CONV_DESCCUDNN_PARAM_DWDESC CUDNN_PARAM_DWDATA_PLACEHOLDER | Convolution descriptor’s mode needs to be CUDNN_CROSS_CORRELATION. Convolution descriptor’s dataType needs to be CUDNN_DATA_FLOAT.… |
| CUDNN_PARAM_DYDESCCUDNN_PARAM_DYDATA_PLACEHOLDER | Tensor is 4 dimensional Datatype is CUDNN_DATA_HALF Layout is NHWC fully packed Alignment is CUDNN_PTR_16B_ALIGNED |

| For the attribute CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING in cudnnFusedOpsConstParamLabel_t |  |  |  |
|---|---|---|---|
| Attribute | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_YSTATS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the sum of y and sum of y square tensors. The shapes need to match t… | NULL |
| X_YSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_YSQSUM_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether sum of y square pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_SCALEBIAS_MEANVAR_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | A common tensor descriptor describing the size, layout and datatype of the batchNorm trained scale, bias and statistics tensors. T… | NULL |
| X_BN_SCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer align… | CUDNN_PTR_NULL |
| X_BN_BIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_SAVED_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm saved mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignmen… | CUDNN_PTR_NULL |
| X_BN_SAVED_INVSTD_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm saved inverse standard deviation pointer in the VariantParamPack will be NULL, or if not, user pro… | CUDNN_PTR_NULL |
| X_BN_RUNNING_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_VAR_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running variance pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the batchNorm equivalent scale and bias tensors. The shapes need to… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |

| For the attribute CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE in cudnnFusedOpsConstParamLabel_t |  |  |  |
|---|---|---|---|
| Attribute | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
| X_BN_MODE | In the setter, the *param should be a pointer to a previously initialized cudnnBatchNormMode_t*. | Describes the mode of operation for the scale, bias and the statistics. As of cuDNN 7.6.0, only CUDNN_BATCHNORM_SPATIAL and CUDNN_… | CUDNN_BATCHNORM_PER_ACTIVATION |
| X_BN_SCALEBIAS_MEANVAR_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t. | A common tensor descriptor describing the size, layout and datatype of the batchNorm trained scale, bias and statistics tensors. T… | NULL |
| X_BN_SCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer align… | CUDNN_PTR_NULL |
| X_BN_BIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm trained bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_MEAN_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running mean pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_RUNNING_VAR_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether the batchNorm running variance pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the batchNorm equivalent scale and bias tensors. The shapes need to… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent scale pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignm… | CUDNN_PTR_NULL |
| X_BN_EQBIAS_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent bias pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignme… | CUDNN_PTR_NULL |

| For the attribute CUDNN_FUSED_CONVOLUTION_SCALE_BIAS_ADD_RELU in cudnnFusedOpsConstParamLabel_tThis operation performs the followi… |  |  |  |
|---|---|---|---|
| Attribute | Expected Descriptor Type Passed in, in the Setter | Description | Default Value After Creation |
| X_XDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout and datatype of the x (input) tensor. | NULL |
| X_XDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether xData pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_CONV_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnConvolutionDescriptor_t*. | Describes the convolution operation. | NULL |
| X_WDESC | In the setter, the *param should be a pointer to a previously initialized cudnnFilterDescriptor_t*. | Filter descriptor describing the size, layout and datatype of the w (filter) tensor. | NULL |
| X_WDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether w (filter) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |
| X_BN_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the α1 scale and bias tensors. The tensor should have shape (1,K,1,1… | NULL |
| X_BN_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm equivalent scale or α1 tensor pointer in the VariantParamPack will be NULL, or if not, user promised p… | CUDNN_PTR_NULL |
| X_ZDESC | In the setter, the *param should be xDesc, a pointer to a previously initialized cudnnTensorDescriptor_t. | Tensor descriptor describing the size, layout and datatype of the z tensor. If unset, then z scale-add term becomes a NOP. | NULL |
| CUDNN_PARAM_ZDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether z tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. If set to C… | CUDNN_PTR_NULL |
| CUDNN_PARAM_BN_Z_EQSCALEBIAS_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the α2 tensor. If set to NULL then scaling for input z becomes a NOP… | NULLPTR |
| CUDNN_PARAM_BN_Z_EQSCALE_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether batchnorm z-equivalent scaling pointer in the VariantParamPack will be NULL, or if not, user promised pointer al… | CUDNN_PTR_NULL |
| X_ACTIVATION_DESC | In the setter, the *param should be a pointer to a previously initialized cudnnActivationDescriptor_t*. | Describes the activation operation. As of 7.6.0, only activation modes of CUDNN_ACTIVATION_RELU and CUDNN_ACTIVATION_IDENTITY are… | NULL |
| X_YDESC | In the setter, the *param should be a pointer to a previously initialized cudnnTensorDescriptor_t*. | Tensor descriptor describing the size, layout and datatype of the y (output) tensor. | NULL |
| X_YDATA_PLACEHOLDER | In the setter, the *param should be a pointer to a previously initialized X_PointerPlaceHolder_t*. | Describes whether y (output) tensor pointer in the VariantParamPack will be NULL, or if not, user promised pointer alignment *. | CUDNN_PTR_NULL |

#### 6.1.3.3. cudnnFusedOpsPointerPlaceHolder_t

| Member | Description |
|---|---|
| CUDNN_PTR_NULL = 0 | Indicates that the pointer to the tensor in the variantPack will be NULL. |
| CUDNN_PTR_ELEM_ALIGNED = 1 | Indicates that the pointer to the tensor in the variantPack will not be NULL, and will have element alignment. |
| CUDNN_PTR_16B_ALIGNED = 2 | Indicates that the pointer to the tensor in the variantPack will not be NULL, and will have 16 byte alignment. |

#### 6.1.3.4. cudnnFusedOpsVariantParamLabel_t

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
	CUDNN_PTR_BN_DBIAS                           = 23,
	CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES  = 100,
	CUDNN_SCALAR_INT64_T_BN_ACCUMULATION_COUNT   = 101,
	CUDNN_SCALAR_DOUBLE_BN_EXP_AVG_FACTOR        = 102,
	CUDNN_SCALAR_DOUBLE_BN_EPSILON               = 103,
	} cudnnFusedOpsVariantParamLabel_t;
```

| Short-Form Used | Stands For |
|---|---|
| Setter | cudnnSetFusedOpsVariantParamPackAttribute() |
| Getter | cudnnGetFusedOpsVariantParamPackAttribute() |
| X_ prefix in the Attribute key column | Stands for CUDNN_PTR_ or CUDNN_SCALAR_ in the enumerator name. |

| For the attribute CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS in cudnnFusedOpsVariantParamLabel_t |  |  |  |  |
|---|---|---|---|---|
| Attribute key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
| X_XDATA | void * | input | Pointer to x (input) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to batchnorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | input | Pointer to batchnorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_WDATA | void * | input | Pointer to w (filter) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute *. | NULL |
| X_YDATA | void * | output | Pointer to y (output) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_YSUM | void * | output | Pointer to sum of y tensor on device, need to agree with previously set CUDNN_PARAM_YSUM_PLACEHOLDER attribute *. | NULL |
| X_YSQSUM | void * | output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_YSQSUM_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| For the attribute CUDNN_FUSED_SCALE_BIAS_ACTIVATION_WGRAD in cudnnFusedOpsVariantParamLabel_t |  |  |  |  |
|---|---|---|---|---|
| Attribute key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
| X_XDATA | void * | input | Pointer to x (input) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to batchnorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | input | Pointer to batchnorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_DWDATA | void * | output | Pointer to dw (filter gradient output) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute… | NULL |
| X_DYDATA | void * | input | Pointer to dy (gradient input) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| For the attribute CUDNN_FUSED_BN_FINALIZE_STATISTICS_TRAINING in cudnnFusedOpsVariantParamLabel_t |  |  |  |  |
|---|---|---|---|---|
| Attribute key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
| X_YSUM | void * | input | Pointer to sum of y tensor on device, need to agree with previously set CUDNN_PARAM_YSUM_PLACEHOLDER attribute *. | NULL |
| X_YSQSUM | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_YSQSUM_PLACEHOLDER attribute *. | NULL |
| X_BN_SCALE | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SCALE_PLACEHOLDER attribute *. | NULL |
| X_BN_BIAS | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_BIAS_PLACEHOLDER attribute *. | NULL |
| X_BN_SAVED_MEAN | void * | output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SAVED_MEAN_PLACEHOLDER attribute *. | NULL |
| X_BN_SAVED_INVSTD | void * | output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SAVED_INVSTD_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_MEAN | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_VAR | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | output | Pointer to batchnorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | output | Pointer to batchnorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_INT64_T_BN_ACCUMULATION_COUNT | int64_t * | input | Pointer to a scalar value in int64_t on host memory. This value should describe the number of tensor elements accumulated in the s… | 0 |
| X_DOUBLE_BN_EXP_AVG_FACTOR | double * | input | Pointer to a scalar value in double on host memory. Factor used in the moving average computation. See exponentialAverageFactor in… | 0.0 |
| X_DOUBLE_BN_EPSILON | double * | input | Pointer to a scalar value in double on host memory. A conditioning constant used in the batch normalization formula. Its value sho… | 0.0 |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| For the attribute CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE in cudnnFusedOpsVariantParamLabel_t |  |  |  |  |
|---|---|---|---|---|
| Attribute key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
| X_BN_SCALE | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_SCALE_PLACEHOLDER attribute *. | NULL |
| X_BN_BIAS | void * | input | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_BIAS_PLACEHOLDER attribute *. | NULL |
| X_BN_RUNNING_MEAN | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER attribute *… | NULL |
| X_BN_RUNNING_VAR | void * | input/output | Pointer to sum of y square tensor on device, need to agree with previously set CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | output | Pointer to batchnorm equivalent scale tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER attri… | NULL |
| X_BN_EQBIAS | void * | output | Pointer to batchnorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER attribu… | NULL |
| X_DOUBLE_BN_EPSILON | double * | input | Pointer to a scalar value in double on host memory. A conditioning constant used in the batch normalization formula. Its value sho… | 0.0 |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…
| For the attribute CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE in cudnnFusedOpsVariantParamLabel_t |  |  |  |  |
|---|---|---|---|---|
| Attribute key | Expected Descriptor Type Passed in, in the Setter | I/O Type | Description | Default Value |
| X_XDATA | void * | input | Pointer to x (image) tensor on device, need to agree with previously set CUDNN_PARAM_XDATA_PLACEHOLDER attribute *. | NULL |
| X_WDATA | void * | input | Pointer to w (filter) tensor on device, need to agree with previously set CUDNN_PARAM_WDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_EQSCALE | void * | input | Pointer to alpha1 or batchnorm equivalent scale tensor on device; need to agree with previously set CUDNN_PARAM_BN_EQSCALE_PLACEHO… | NULL |
| X_ZDATA | void * | input | Pointer to z ( tensor on device; Need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_BN_Z_EQSCALE | void * | input | Pointer to alpha2, equivalent scale tensor for z; Need to agree with previously set CUDNN_PARAM_BN_Z_EQSCALE_PLACEHOLDER attribute… | NULL |
| X_BN_Z_EQBIAS | void * | input | Pointer to batchnorm equivalent bias tensor on device, need to agree with previously set CUDNN_PARAM_BN_Z_EQBIAS_PLACEHOLDER attri… | NULL |
| X_YDATA | void * | output | Pointer to y (output) tensor on device, need to agree with previously set CUDNN_PARAM_YDATA_PLACEHOLDER attribute *. | NULL |
| X_WORKSPACE | void * | input | Pointer to user allocated workspace on device. Can be NULL if the workspace size requested is 0. | NULL |
| X_SIZE_T_WORKSPACE_SIZE_IN_BYTES | size_t * | input | Pointer to a size_t value in host memory describing the user allocated workspace size in bytes. The amount needs to be equal or la… | 0 |

- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_NULL, then the device pointer in the VariantParamPack needs to be NULL as well.
- If the corresponding pointer placeholder in ConstParamPack is set to CUDNN_PTR_ELEM_ALIGNED or CUDNN_PTR_16B_ALIGNED, then the device pointer in the VariantParamPack may not be NUL…

## 6.2. API Functions

### 6.2.1. cudnnCnnTrainVersionCheck()

```c
cudnnStatus_t cudnnCnnTrainVersionCheck(void)
```

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The version is consistent with other sub-libraries.
- **`CUDNN_STATUS_VERSION_MISMATCH`**：The version of CnnTrain is not consistent with other sub-libraries. Users should check the installation and make sure all sub-component versions are consistent.

### 6.2.2. cudnnConvolutionBackwardBias()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*resultValue + beta[0]*…
```c
dstValue = alpha[0]*resultValue + beta[0]*priorDstValue
```

- **`dyDesc`**：Input. Handle to the previously initialized input tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`dbDesc`**：Input. Handle to the previously initialized output tensor descriptor.
- **`db`**：Output. Data pointer to GPU memory associated with the output tensor descriptor dbDesc.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The function does not support the provided configuration.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters n, height, or width of the output tensor is not 1. The numbers of feature maps of the input tensor and outpu…

### 6.2.3. cudnnConvolutionBackwardFilter()

```c
cudnnStatus_t cudnnConvolutionBackwardFilter(
    cudnnHandle_t                       handle,
    const void                         *alpha,
    const cudnnTensorDescriptor_t       xDesc,
    const void                         *x,
    const cudnnTensorDescriptor_t       dyDesc,
    const void                         *dy,
    const cudnnConvolutionDescriptor_t  convDesc,
    cudnnConvolutionBwdFilterAlgo_t     algo,
    void                               *workSpace,
    size_t                              workSpaceSizeInBytes,
    const void                         *beta,
    const cudnnFilterDescriptor_t       dwDesc,
    void                               *dw)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context. For more information, refer to cudnnHandle_t.
- **`alpha, beta`**：Input. Pointers to scaling factors (in host memory) used to blend the computation result with prior value in the output layer as follows: dstValue = alpha[0]*result + beta[0]*prior…
```c
dstValue = alpha[0]*result + beta[0]*priorDstValue
```

- **`xDesc`**：Input. Handle to a previously initialized tensor descriptor. For more information, refer to cudnnTensorDescriptor_t.
- **`x`**：Input. Data pointer to GPU memory associated with the tensor descriptor xDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the backpropagation gradient tensor descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor. For more information, refer to cudnnConvolutionDescriptor_t.
- **`algo`**：Input. Enumerant that specifies which convolution algorithm should be used to compute the results. For more information, refer to cudnnConvolutionBwdFilterAlgo_t.
- **`workSpace`**：Input. Data pointer to GPU memory to a workspace needed to be able to execute the specified algorithm. If no workspace is needed for a particular algorithm, that pointer can be NIL…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.
- **`dwDesc`**：Input. Handle to a previously initialized filter gradient descriptor. For more information, refer to cudnnFilterDescriptor_t.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter gradient descriptor dwDesc that carries the result.

#### Supported configurations

This function supports the following combinations of data types for xDesc, dyDesc, convDesc, and dwDesc.

| Data Type Configurations | xDesc, dyDesc, and dwDesc Data Type | convDesc Data Type |
|---|---|---|
| TRUE_HALF_CONFIG (only supported on architectures with true FP16 support, meaning, compute capability 5.3 and later) | CUDNN_DATA_HALF | CUDNN_DATA_HALF |
| PSEUDO_HALF_CONFIG | CUDNN_DATA_HALF | CUDNN_DATA_FLOAT |
| PSEUDO_BFLOAT16_CONFIG | CUDNN_DATA_BFLOAT16 | CUDNN_DATA_FLOAT |
| FLOAT_CONFIG | CUDNN_DATA_FLOAT | CUDNN_DATA_FLOAT |
| DOUBLE_CONFIG | CUDNN_DATA_DOUBLE | CUDNN_DATA_DOUBLE |

#### Supported algorithms

The table below shows the list of the supported 2D and 3D convolutions. The 2D convolutions are described first, followed by the 3D convolutions.

- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0 (_ALGO_0)
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1 (_ALGO_1)
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3 (_ALGO_3)
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT (_FFT)
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING (_FFT_TILING)
- CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED (_WINOGRAD_NONFUSED)
- CUDNN_TENSOR_NCHW (_NCHW)
- CUDNN_TENSOR_NHWC (_NHWC)
- CUDNN_TENSOR_NCHW_VECT_C (_NCHW_VECT_C)
| Filter descriptor dwDesc: _NHWC (refer to cudnnTensorFormat_t) |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 and _ALGO_1 |  | NHWC HWC-packed. | NHWC HWC-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG |  |

| Filter descriptor dwDesc: _NCHW |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 | No | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | Yes | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIGTRUE_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _FFT | Yes | NCHW CHW-packed | NCHW CHW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 xDesc feature map height + 2 * convDesc zero-padding h… |
| _ALGO_3 | No | All except _NCHW_VECT_C | NCHW CHW-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 |
| _WINOGRAD_NONFUSED | Yes | All except _NCHW_VECT_C | NCHW CHW-packed | TRUE_HALF_CONFIGPSEUDO_HALF_CONFIG PSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 convDesc vertical and horizontal filter stride must eq… |
| _FFT_TILING | Yes | NCHW CHW-packed | NCHW CHW-packed | PSEUDO_HALF_CONFIGFLOAT_CONFIG DOUBLE_CONFIG | Dilation: 1 for all dimensions convDesc Group Count Support: Greater than 0 dyDesc width or height must equal 1 (the same dimensio… |

| Filter descriptor dwDesc: _NCHW |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name (3D Convolutions) | Deterministic (Yes or No) | Tensor Formats Supported for dyDesc | Tensor Formats Supported for dxDesc | Data Type Configurations Supported | Important |
| _ALGO_0 | No | All except _NCDHW_VECT_C. | NCDHW CDHW-packed NCDHW W-packed NDHWC | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_1 | No | All except _NCDHW_VECT_C | NCDHW CDHW-packed NCDHW W-packed NDHWC | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |
| _ALGO_3 | No | NCDHW fully-packed | NCDHW fully-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOAT16_CONFIG FLOAT_CONFIG DOUBLE_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

| Filter descriptor dwDesc: _NHWC |  |  |  |  |  |
|---|---|---|---|---|---|
| Algo Name (3D Convolutions) | Deterministic (Yes or No) | Tensor Formats Supported for xDesc | Tensor Formats Supported for dyDesc | Data Type Configurations Supported | Important |
| _ALGO_1 | Yes | NDHWC HWC-packed | NDHWC HWC-packed | PSEUDO_HALF_CONFIGPSEUDO_BFLOT16_CONFIG FLOAT_CONFIG TRUE_HALF_CONFIG | Dilation: greater than 0 for all dimensions convDesc Group Count Support: Greater than 0 |

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The operation was launched successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: At least one of the following is NULL: handle, xDesc, dyDesc, convDesc, dwDesc, xData, dyData, dwData, alpha, or beta xDesc and dy…
- yDesc or dwDesc indicate an output channel count that isn't a multiple of group count (if group count has been set in convDesc).
- **`CUDNN_STATUS_NOT_SUPPORTED`**：At least one of the following conditions are met: xDesc or dyDesc have negative tensor striding xDesc, dyDesc or dwDesc has a number of dimensions that is not 4 or 5 The chosen alg…
- **`CUDNN_STATUS_MAPPING_ERROR`**：An error occurs during the texture object creation associated with the filter data.
- **`CUDNN_STATUS_EXECUTION_FAILED`**：The function failed to launch on the GPU.

### 6.2.4. cudnnCreateFusedOpsConstParamPack()

```c
cudnnStatus_t cudnnCreateFusedOpsConstParamPack(
	cudnnFusedOpsConstParamPack_t *constPack, 
	cudnnFusedOps_t ops);		
```

#### Parameters

- **`constPack`**：Input. The opaque structure that is created by this function. For more information, refer to cudnnFusedOpsConstParamPack_t.
- **`ops`**：Input. The specific sequence of computations to perform in the cudnnFusedOps computations, as defined in the enumerant type cudnnFusedOps_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If either constPack or ops is NULL.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：If the descriptor is created successfully.

### 6.2.5. cudnnCreateFusedOpsPlan()

```c
cudnnStatus_t cudnnCreateFusedOpsPlan(
	cudnnFusedOpsPlan_t *plan, 
	cudnnFusedOps_t ops);		
```

#### Parameters

- **`plan`**：Input. A pointer to the instance of the descriptor created by this function.
- **`ops`**：Input. The specific sequence of fused operations computations for which this plan descriptor should be created. For more information, refer to cudnnFusedOps_t.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If either the input *plan is NULL or the ops input is not a valid cudnnFusedOp enum.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_SUCCESS`**：The plan descriptor is created successfully.

### 6.2.6. cudnnCreateFusedOpsVariantParamPack()

```c
cudnnStatus_t cudnnCreateFusedOpsVariantParamPack(
	cudnnFusedOpsVariantParamPack_t *varPack, 
	cudnnFusedOps_t ops);		
```

#### Parameters

- **`varPack`**：Input. Pointer to the descriptor created by this function. For more information, refer to cudnnFusedOpsVariantParamPack_t.
- **`ops`**：Input. The specific sequence of fused operations computations for which this descriptor should be created.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor is successfully created.
- **`CUDNN_STATUS_ALLOC_FAILED`**：The resources could not be allocated.
- **`CUDNN_STATUS_BAD_PARAM`**：If any input is invalid.

### 6.2.7. cudnnDestroyFusedOpsConstParamPack()

```c
cudnnStatus_t cudnnDestroyFusedOpsConstParamPack(
	cudnnFusedOpsConstParamPack_t constPack);		
```

#### Parameters

- **`constPack`**：Input. The cudnnFusedOpsConstParamPack_t structure that should be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：If the descriptor is destroyed successfully.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：If the ops enum value is not supported or invalid.

### 6.2.8. cudnnDestroyFusedOpsPlan()

```c
cudnnStatus_t cudnnDestroyFusedOpsPlan(
	cudnnFusedOpsPlan_t plan);		
```

#### Parameters

- **`plan`**：Input. The descriptor that should be destroyed by this function.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：If either the plan descriptor is NULL or the descriptor is successfully destroyed.

### 6.2.9. cudnnDestroyFusedOpsVariantParamPack()

```c
cudnnStatus_t cudnnDestroyFusedOpsVariantParamPack(
	cudnnFusedOpsVariantParamPack_t varPack);		
```

#### Parameters

- **`varPack`**：Input. The descriptor that should be destroyed.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor is successfully destroyed.

### 6.2.10. cudnnFindConvolutionBackwardFilterAlgorithm()

```c
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithm(
cudnnHandle_t                          handle,
const cudnnTensorDescriptor_t          xDesc,
const cudnnTensorDescriptor_t          dyDesc,
const cudnnConvolutionDescriptor_t     convDesc,
const cudnnFilterDescriptor_t          dwDesc,
const int                              requestedAlgoCount,
int                                   *returnedAlgoCount,
cudnnConvolutionBwdFilterAlgoPerf_t   *perfResults)
```

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdFilterAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried th…

- This function is host blocking.
- It is recommended to run this function prior to allocating layer data; doing otherwise may needlessly inhibit some algorithm options due to resource usage.

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. xDesc, dyDesc, or dwDesc are not allocated properly. xDesc, dyDesc, or dwDesc has fewer than 1 d…
- **`CUDNN_STATUS_ALLOC_FAILED`**：This function was unable to allocate memory to store sample input, filters and output.
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 6.2.11. cudnnFindConvolutionBackwardFilterAlgorithmEx()

```c
cudnnStatus_t cudnnFindConvolutionBackwardFilterAlgorithmEx(
    cudnnHandle_t                          handle,
    const cudnnTensorDescriptor_t          xDesc,
    const void                            *x,
    const cudnnTensorDescriptor_t          dyDesc,
    const void                            *dy,
    const cudnnConvolutionDescriptor_t     convDesc,
    const cudnnFilterDescriptor_t          dwDesc,
    void                                  *dw,
    const int                              requestedAlgoCount,
    int                                   *returnedAlgoCount,
    cudnnConvolutionBwdFilterAlgoPerf_t   *perfResults,
    void                                  *workSpace,
    size_t                                 workSpaceSizeInBytes)
```

Memory is allocated via cudaMalloc(). The performance metrics are returned in the user-allocated array of cudnnConvolutionBwdFilterAlgoPerf_t. These metrics are written in a sorted fashion where the first element has the lowest compute time. The total number of resulting algorithms can be queried th…

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`x`**：Input. Data pointer to GPU memory associated with the filter descriptor xDesc.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`dy`**：Input. Data pointer to GPU memory associated with the tensor descriptor dyDesc.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`dw`**：Input/Output. Data pointer to GPU memory associated with the filter descriptor dwDesc. The content of this tensor will be overwritten with arbitrary values.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.
- **`workSpace`**：Input. Data pointer to GPU memory is a necessary workspace for some algorithms. The size of this workspace will determine the availability of algorithms. A NIL pointer is considere…
- **`workSpaceSizeInBytes`**：Input. Specifies the size in bytes of the provided workSpace.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: handle is not allocated properly. xDesc, dyDesc, or dwDesc are not allocated properly. xDesc, dyDesc, or dwDesc has fewer than 1 d…
- **`CUDNN_STATUS_INTERNAL_ERROR`**：At least one of the following conditions are met: The function was unable to allocate necessary timing objects. The function was unable to deallocate necessary timing objects. The…

### 6.2.12. cudnnFusedOpsExecute()

```c
cudnnStatus_t cudnnFusedOpsExecute(
	cudnnHandle_t handle, 
	const cudnnFusedOpsPlan_t plan, 
	cudnnFusedOpsVariantParamPack_t varPack);		
```

#### Parameters

- **`handle`**：Input. Pointer to the cuDNN library context.
- **`plan`**：Input. Pointer to a previously-created and initialized plan descriptor.
- **`varPack`**：Input. Pointer to the descriptor to the variant parameters pack.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If the type of cudnnFusedOps_t in the plan descriptor is unsupported.

### 6.2.13. cudnnGetConvolutionBackwardFilterAlgorithmMaxCount()

```c
cudnnStatus_t cudnnGetConvolutionBackwardFilterAlgorithmMaxCount(
    cudnnHandle_t       handle,
    int                 *count)
```

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`count`**：Output. The resulting maximum count of algorithms.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The function was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：The provided handle is not allocated properly.

### 6.2.14. cudnnGetConvolutionBackwardFilterAlgorithm_v7()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`requestedAlgoCount`**：Input. The maximum number of elements to be stored in perfResults.
- **`returnedAlgoCount`**：Output. The number of output elements stored in perfResults.
- **`perfResults`**：Output. A user-allocated array to store performance metrics sorted ascending by compute time.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: One of the parameters handle, xDesc, dyDesc, convDesc, dwDesc, perfResults, or returnedAlgoCount is NULL. The numbers of feature m…

### 6.2.15. cudnnGetConvolutionBackwardFilterWorkspaceSize()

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

#### Parameters

- **`handle`**：Input. Handle to a previously created cuDNN context.
- **`xDesc`**：Input. Handle to the previously initialized input tensor descriptor.
- **`dyDesc`**：Input. Handle to the previously initialized input differential tensor descriptor.
- **`convDesc`**：Input. Previously initialized convolution descriptor.
- **`dwDesc`**：Input. Handle to a previously initialized filter descriptor.
- **`algo`**：Input. Enumerant that specifies the chosen convolution algorithm.
- **`sizeInBytes`**：Output. Amount of GPU memory needed as workspace to be able to execute a forward convolution with the specified algo.

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The query was successful.
- **`CUDNN_STATUS_BAD_PARAM`**：At least one of the following conditions are met: The numbers of feature maps of the input tensor and output tensor differ. The dataType of the two tensor descriptors or the filter…
- **`CUDNN_STATUS_NOT_SUPPORTED`**：The combination of the tensor descriptors, filter descriptor and convolution descriptor is not supported for the specified algorithm.

### 6.2.16. cudnnGetFusedOpsConstParamPackAttribute()

```c
cudnnStatus_t cudnnGetFusedOpsConstParamPackAttribute(
	const cudnnFusedOpsConstParamPack_t constPack,
	cudnnFusedOpsConstParamLabel_t paramLabel,
	void *param,
	int *isNULL);		
```

#### Parameters

- **`constPack`**：Input. The opaque cudnnFusedOpsConstParamPack_t structure that contains the various problem size information, such as the shape, layout and the type of tensors, and the descriptors…
- **`paramLabel`**：Input. Several types of descriptors can be retrieved by this getter function. The param input points to the descriptor itself, and this input indicates the type of the descriptor p…
- **`param`**：Input. Data pointer to the host memory associated with the descriptor that should be retrieved. The type of this descriptor depends on the value of paramLabel. For the given paramL…
- **`isNULL`**：Input/Output. Users must pass a pointer to an integer in the host memory in this field. If the value in the constPack associated with the given paramLabel is by default NULL or pre…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor values are retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either constPack, param or isNULL is NULL; or if paramLabel is invalid.

### 6.2.17. cudnnGetFusedOpsVariantParamPackAttribute()

```c
cudnnStatus_t cudnnGetFusedOpsVariantParamPackAttribute(
	const cudnnFusedOpsVariantParamPack_t varPack,
	cudnnFusedOpsVariantParamLabel_t paramLabel,
	void *ptr);		
```

#### Parameters

- **`varPack`**：Input. Pointer to the cudnnFusedOps variant parameter pack (varPack) descriptor.
- **`paramLabel`**：Input. Type of the buffer pointer parameter (in the varPack descriptor). For more information, refer to cudnnFusedOpsConstParamLabel_t. The retrieved descriptor values vary accordi…
- **`ptr`**：Output. Pointer to the host or device memory where the retrieved value is written by this function. The data type of the pointer, and the host/device memory location, depend on the…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor values are retrieved successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If either varPack or ptr is NULL, or if paramLabel is set to invalid value.

### 6.2.18. cudnnMakeFusedOpsPlan()

```c
cudnnStatus_t cudnnMakeFusedOpsPlan(
	cudnnHandle_t handle,
	cudnnFusedOpsPlan_t plan,
	const cudnnFusedOpsConstParamPack_t constPack,
	size_t *workspaceSizeInBytes); 		
```

#### Parameters

- **`handle`**：Input. Pointer to the cuDNN library context.
- **`plan`**：Input. Pointer to a previously-created and initialized plan descriptor.
- **`constPack`**：Input. Pointer to the descriptor to the const parameters pack.
- **`workspaceSizeInBytes`**：Output. The amount of workspace size the user should allocate for the execution of this plan.

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If any of the inputs is NULL, or if the type of cudnnFusedOps_t in the constPack descriptor is unsupported.
- **`CUDNN_STATUS_SUCCESS`**：The function executed successfully.

### 6.2.19. cudnnSetFusedOpsConstParamPackAttribute()

```c
cudnnStatus_t cudnnSetFusedOpsConstParamPackAttribute(
	cudnnFusedOpsConstParamPack_t constPack,
	cudnnFusedOpsConstParamLabel_t paramLabel,
	const void *param);		
```

#### Parameters

- **`constPack`**：Input. The opaque cudnnFusedOpsConstParamPack_t structure that contains the various problem size information, such as the shape, layout and the type of tensors, the descriptors for…
- **`paramLabel`**：Input. Several types of descriptors can be set by this setter function. The param input points to the descriptor itself, and this input indicates the type of the descriptor pointed…
- **`param`**：Input. Data pointer to the host memory, associated with the specific descriptor. The type of the descriptor depends on the value of paramLabel. For more information, refer to the t…

#### Returns

- **`CUDNN_STATUS_SUCCESS`**：The descriptor is set successfully.
- **`CUDNN_STATUS_BAD_PARAM`**：If constPack is NULL, or if paramLabel or the ops setting for constPack is invalid.

### 6.2.20. cudnnSetFusedOpsVariantParamPackAttribute()

```c
cudnnStatus_t cudnnSetFusedOpsVariantParamPackAttribute(
	cudnnFusedOpsVariantParamPack_t varPack,
	cudnnFusedOpsVariantParamLabel_t paramLabel,
	void *ptr);		
```

#### Parameters

- **`varPack`**：Input. Pointer to the cudnnFusedOps variant parameter pack (varPack) descriptor.
- **`paramLabel`**：Input. Type to which the buffer pointer parameter (in the varPack descriptor) is set by this function. For more information, refer to cudnnFusedOpsConstParamLabel_t.
- **`ptr`**：Input. Pointer, to the host or device memory, to the value to which the descriptor parameter is set. The data type of the pointer, and the host/device memory location, depend on th…

#### Returns

- **`CUDNN_STATUS_BAD_PARAM`**：If varPack is NULL or if paramLabel is set to an unsupported value.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was set successfully.

---
上一章：[[cuDNN897-API-Ch05-CnnInfer]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch07-AdvInfer]]
