---
title: cuDNN Latest Developer Guide 03 - Graphs（第 2/5 部分）
source: https://docs.nvidia.com/cudnn/developer/graph-api
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Graphs」（第 2/5 部分）（Developer Guide）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - Developer
  - latest
---

# 3. Graphs（第 2/5 部分）

> 官方頁面：<https://docs.nvidia.com/cudnn/developer/graph-api>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-DG-Ch02-CoreConcepts]]、[[cuDNN897-DG-Ch02-CoreConcepts]]。


| Pattern                             | Dimension | Layout                                                                                                 |                                                                                                                                                   |                                                                                       |                                                                                                                                                                                                          |                                                                     |                                                                                                                                     |                                                                                                             |
| ----------------------------------- | --------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `Matmul` fusions                    |           | Tensor C must have dimension `dim[B, M, N]` and be the first input operand of each operation.          | Dimensions of other input tensors to g2 can be `dim[1, 1, 1]`, `dim[B, M, 1]`, `dim[B, 1, N]`, or `dim[B, M, N]`.                                 | Dimensions of output tensors from g2 can be `dim[B, M, N]`.                           | If the last operation in g2 is `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR`, the dimension of the last output tensor can be `dim[1, 1, 1]`, `dim[B, M, 1]`, or `dim[B, 1, N]`.                         |                                                                     | All tensors can be in either fully packed row-major layout or fully packed column-major layout, but need to be the same.            | If `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR` operation presents, all tensor layouts must be row-major. |
| `ConvolutionFwd` fusions            |           | Tensor Y must have dimension `dim[N, K, (O,) P, Q]` and be the first input operand of each operation.  | Dimensions of other input tensors to g2 can be `dim[1, 1, (1,) 1, 1]`, `dim[N, 1, (O,) P, Q]`, `dim[1, K, (1,) 1, 1]`, or `dim[N, K, (O,) P, Q]`. | Dimensions of output tensors from g2 can be `dim[N, K, (O,) P, Q]`.                   | If the last operation in g2 is `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR`, the dimension of the last output tensor can be `dim[1, 1, (1,) 1, 1]`, `dim[N, 1, (O,) P, Q]`, or `dim[1, K, (1,) 1, 1]`. | All tensors must be in a fully packed NHWC layout.                  |                                                                                                                                     |                                                                                                             |
| `ConvolutionBwdFilter` fusions      |           | Tensor dw must have dimension `dim[K, C, (T,) R, S]` and be the first input operand of each operation. | Dimensions of other input tensors to g2 can be `dim[1, 1, (1,) 1, 1]`, `dim[1, C, (T,) R, S]`, `dim[K, 1, (1,) 1, 1]`, or `dim[K, C, (T,) R, S]`. | Dimensions of output tensors from g2 can be `dim[K, C, (T,) R, S]`.                   | If the last operation in g2 is `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR`, the dimension of the last output tensor can be `dim[1, 1, (1,) 1, 1]`, `dim[1, C, (T,) R, S]`, or `dim[K, 1, (1,) 1, 1]`. | All tensors must be in a fully packed NHWC layout.                  |                                                                                                                                     |                                                                                                             |
| `ConvolutionBwdData` fusions        |           | Tensor dx must have dimension `dim[N, C, (D,) H, W]` and be the first input operand of each operation. | Dimensions of other input tensors to g2 can be `dim[1, 1, (1,) 1, 1]`, `dim[N, 1, (D,) H, W]`, `dim[1, C, (1,) 1, 1]`, or `dim[N, C, (D,) H, W]`. | Dimensions of output tensors from g2 can be `dim[N, C, (D,) H, W]`.                   | If the last operation in g2 is `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR`, the dimension of the last output tensor can be `dim[1, 1, (1,) 1, 1]`, `dim[N, 1, (D,) H, W]`, or `dim[1, C, (1,) 1, 1]`. | All tensors must be in a fully packed NHWC layout.                  |                                                                                                                                     |                                                                                                             |
| `Pointwise` and `Reduction` fusions |           | If all tensors are 3D, the same dimension requirements as `Matmul` g2.                                 | If all tensors are 4D or 5D, the same dimension requirements as `ConvolutionFwd`, `ConvolutionBwdFilter`, and `ConvolutionBwdData` g2.            | `CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR` operation does not support 3D tensors. |                                                                                                                                                                                                          | If all tensors are 3D, the same layout requirements as `Matmul` g2. | If all tensors are 4D or 5D, the same layout requirements as `ConvolutionFwd`, `ConvolutionBwdFilter`, and `ConvolutionBwdData` g2. |                                                                                                             |

#### Operation Specific Constraints for the Runtime Fusion Engines

Every operation in the supported generic patterns of the runtime fusion engines is subject to a few specific constraints regarding their parameter surface. The following subsections document these.

Note that these constraints are in addition to (1) any constraints mentioned in the [Backend Descriptor Types](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#graph-backend-desc-types), and (2) limitations in relation to other operations in the directed acyclic graph (DAG), as mentioned in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section.

##### Matmul

This operation represents matrix-matrix multiplication: A \* B = C. For complete details on the interface, refer to the [CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-matmul-descriptor) section.

##### Convolutions

There are three operation nodes that represent different types of convolutions namely:

`ConvolutionFwd`

This operation represents forward convolution, that is, computing the response tensor of image tensor convoluted with filter tensor. For complete details on the interface, as well as general constraints, refer to the [CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-convolution-forward-descriptor) section.

`ConvolutionBwdFilter`

This operation represents convolution backward filters, that is, computing filter gradients from a response and an image tensor. For complete details on the interface, as well as general constraints, refer to the [CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-convolution-backward-filter-descriptor) section.

`ConvolutionBwdData`

This operation represents convolution backward data, that is, computing input data gradients from a response and a filter tensor. For complete details on the interface, as well as general constraints, refer to the [CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-convolution-backward-data-descriptor) section.

|                        | Input Tensor Attribute Name                                                                       | Output Tensor Attribute Name                     |
| ---------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `ConvolutionFwd`       | `CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X`, `CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W`        | `CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y`     |
| `ConvolutionBwdFilter` | `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X`, `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY` | `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW` |
| `ConvolutionBwdData`   | `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W`, `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY`     | `CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX`   |

The FP8 data type since NVIDIA Ada Lovelace architecture has two variants: `CUDNN_DATA_FP8_E4M3` and `CUDNN_DATA_FP8_E5M2` as I/O data types. Using them as inputs to the operation will result in FP8 Tensor Cores being used. The precision of the accumulation inside the FP8 Tensor Cores is controlled by the compute type, which may have one of two possible values: `CUDNN_DATA_FLOAT` and `CUDNN_DATA_FAST_FLOAT_FOR_FP8`.

`CUDNN_DATA_FAST_FLOAT_FOR_FP8` is faster and sufficiently accurate for inference or the forward pass of training. However, for FP8 training backward pass computations (that is, computing weight and activation gradients), we recommend choosing the more accurate `CUDNN_DATA_FLOAT` compute type to preserve a higher level of accuracy which may be necessary for some models.

| Operation            | Recommended I/O Type                         | Recommended Compute Type                            |
| -------------------- | -------------------------------------------- | --------------------------------------------------- |
| `ConvolutionFwd`     | `CUDNN_DATA_FP8_E4M3`                        | `CUDNN_DATA_FAST_FLOAT_FOR_FP8`, `CUDNN_DATA_FLOAT` |
| `ConvolutionBwdData` | `CUDNN_DATA_FP8_E4M3`                        | `CUDNN_DATA_FLOAT`                                  |
| `BatchNorm`          | `CUDNN_DATA_FP8_E4M3`                        | `CUDNN_DATA_FLOAT`                                  |
| `Pooling`            | `CUDNN_DATA_FP8_E4M3`, `CUDNN_DATA_FP8_E5M2` | `CUDNN_DATA_FLOAT`                                  |
| `Pointwise`          | `CUDNN_DATA_FP8_E4M3`, `CUDNN_DATA_FP8_E5M2` | `CUDNN_DATA_FLOAT`                                  |

##### Pointwise

Represents a pointwise operation that implements the equation `Y = op (alpha1 * X)` or `Y = op (alpha1 * X, alpha2 * B)`. Refer to the [CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-pointwise-descriptor) and [CUDNN_BACKEND_POINTWISE_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-pointwise-descriptor) sections for more information and general constraints.

The following tables list the constraints for `Pointwise` operations, in addition to the general constraints listed above, and any constraints listed in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section, in relation to other operations. Note that these additional constraints only apply when these operations are used in the runtime fusion engines.

| Attribute                                                                                                                                                                                              | Requirement                                      |                                                                                                                                                                                   |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                           |                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Tensor data type for `CUDNN_ATTR_OPERATION_POINTWISE_XDESC`, `CUDNN_ATTR_OPERATION_POINTWISE_YDESC` and, if applicable, `CUDNN_ATTR_OPERATION_POINTWISE_BDESC`, `CUDNN_ATTR_OPERATION_POINTWISE_TDESC` | For all operators, all data types are supported. |                                                                                                                                                                                   |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                           |                                                                               |
| `CUDNN_ATTR_POINTWISE_MATH_PREC`                                                                                                                                                                       |                                                  | For any of the logical operators (`CUDNN_POINTWISE_LOGICAL_AND`, `CUDNN_POINTWISE_LOGICAL_OR`, and `CUDNN_POINTWISE_LOGICAL_NOT`), math precision needs to be `CUDNN_DATA_INT32`. | For any of the following operations (`CUDNN_POINTWISE_ADD`, `CUDNN_POINTWISE_ADD_SQUARE`, `CUDNN_POINTWISE_DIV`, `CUDNN_POINTWISE_MAX`, `CUDNN_POINTWISE_MIN`, `CUDNN_POINTWISE_MOD`, `CUDNN_POINTWISE_ABS`, `CUDNN_POINTWISE_CEIL`, `CUDNN_POINTWISE_FLOOR`, `CUDNN_POINTWISE_MUL`, `CUDNN_POINTWISE_SUB`, `CUDNN_POINTWISE_NEG`, `CUDNN_POINTWISE_CMP_EQ`, `CUDNN_POINTWISE_CMP_NEQ`, `CUDNN_POINTWISE_CMP_GT`, `CUDNN_POINTWISE_CMP_GE`, `CUDNN_POINTWISE_CMP_LT`, `CUDNN_POINTWISE_CMP_LE`, `CUDNN_POINTWISE_GEN_INDEX`, `CUDNN_POINTWISE_BINARY_SELECT`), math precision can be either `CUDNN_DATA_FLOAT` or `CUDNN_DATA_INT32`. | For any of the `CUDNN_POINTWISE_IDENTITY` operations, the math precision can be any data type. However, if the math precision is other than `CUDNN_DATA_INT32` or `CUDNN_DATA_FLOAT`, the input data type, the output data type, and the math precision must be the same. | For all other operators, only `CUDNN_DATA_FLOAT` math precision is supported. |
| `CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1`                                                                                                                                                                | `1.0f`                                           |                                                                                                                                                                                   |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                           |                                                                               |
| `CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2`                                                                                                                                                                | `1.0f`                                           |                                                                                                                                                                                   |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                           |                                                                               |

| Attribute                                                                                                                                                      | Requirement |                                                                                                                                                                                                                            |                                                                |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Tensor data type for `CUDNN_ATTR_OPERATION_POINTWISE_XDESC`, `CUDNN_ATTR_OPERATION_POINTWISE_YDESC` and, if applicable, `CUDNN_ATTR_OPERATION_POINTWISE_BDESC` |             | For any of the logical operators (`CUDNN_POINTWISE_LOGICAL_AND`, `CUDNN_POINTWISE_LOGICAL_OR`, and `CUDNN_POINTWISE_LOGICAL_NOT`), data type can be any of `CUDNN_DATA_INT32`, `CUDNN_DATA_INT8`, or `CUDNN_DATA_BOOLEAN`. | For all other operators, all data types are supported.         |
| `CUDNN_ATTR_POINTWISE_MATH_PREC`                                                                                                                               |             | For any of the logical operators (`CUDNN_POINTWISE_LOGICAL_AND`, `CUDNN_POINTWISE_LOGICAL_OR`, and `CUDNN_POINTWISE_LOGICAL_NOT`), math precision needs to be `CUDNN_DATA_BOOLEAN`.                                        | For all other operators, only `CUDNN_DATA_FLOAT` is supported. |
| `CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1`                                                                                                                        | `1.0f`      |                                                                                                                                                                                                                            |                                                                |
| `CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2`                                                                                                                        | `1.0f`      |                                                                                                                                                                                                                            |                                                                |

##### GenStats

Represents an operation that generates per-channel statistics. Refer to the [CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-gen-stats-descriptor) section for more information and general constraints.

The following table lists the constraints for GenStats operations, in addition to the general constraints listed above, and any constraints listed in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section, in relation to other operations. Note that these additional constraints only apply when GenStats operations are used in the runtime fusion engines.

| Attribute                                                                                                                                       | Requirement                                                                        |                                                                |                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Tensor data type for `CUDNN_ATTR_OPERATION_GENSTATS_XDESC`                                                                                      |                                                                                    | Prior to the NVIDIA Ampere architecture GPU: `CUDNN_DATA_HALF` | On NVIDIA Ampere architecture and later: `CUDNN_DATA_HALF` and `CUDNN_DATA_FLOAT` |
| Tensor shape for `CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC` and `CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC`                                          | Both should be of shape \[1, C, 1, 1] for 2D conv or \[1, C, 1, 1, 1] for 3D conv. |                                                                |                                                                                   |
| Tensor data type for `CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC` and `CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC`                                      | `CUDNN_DATA_FLOAT`                                                                 |                                                                |                                                                                   |
| `CUDNN_ATTR_POINTWISE_MATH_PREC`                                                                                                                | `CUDNN_DATA_FLOAT`                                                                 |                                                                |                                                                                   |
| Tensor layout for `CUDNN_ATTR_OPERATION_GENSTATS_XDESC`, `CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC`, and `CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC` | NHWC fully packed                                                                  |                                                                |                                                                                   |

##### Reduction

This operation represents reducing values of a tensor in one or more dimensions. Refer to the [CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-reduction-descriptor) section for more information and general constraints.

The following table lists constraints for Reduction forward operations, in addition to the general constraints listed above, and any constraints listed in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section, in relation to other operations. Note that these additional constraints only apply when Reduction operations are used in the runtime fusion engines.

| Attribute                                                                                           | Requirement                                                                         |
| --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Tensor data type for `CUDNN_ATTR_OPERATION_REDUCTION_YDESC`                                         | `CUDNN_DATA_FLOAT`                                                                  |
| `CUDNN_ATTR_REDUCTION_COMP_TYPE`                                                                    | `CUDNN_DATA_FLOAT`                                                                  |
| Tensor layout for `CUDNN_ATTR_OPERATION_REDUCTION_XDESC` and `CUDNN_ATTR_OPERATION_REDUCTION_YDESC` | NHWC/NDHWC/BMN fully packed                                                         |
| `CUDNN_ATTR_REDUCTION_OPERATOR`                                                                     | `CUDNN_REDUCE_TENSOR_ADD`, `CUDNN_REDUCE_TENSOR_MIN`, and `CUDNN_REDUCE_TENSOR_MAX` |

##### ResampleFwd

This operation represents resampling of the spatial dimensions of an image to a desired value. Resampling is supported in both directions, upsampling and downsampling. Downsampling represents the standard operation of pooling, commonly used in convolutional neural networks. Refer to the [CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-resample-fwd-descriptor) section for more information and general constraints.

The following are constraints for `ResampleFwd` operations, in addition to the general constraints listed above, and any constraints listed in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section, in relation to other operations. Note that these additional constraints only apply when `ResampleFwd` operations are used in the runtime fusion engines.

We allow a choice amongst four modes for resample. All modes have the following common support specifications:

* Supported layout: NHWC or NDHWC, NCHW or NCDHW
* Spatial dimensions supported: 2 or 3
* Input dimensions supported: 4 or 5
* Packed boolean data type is not supported.
* If specified, the index tensor dimension should be equal to the response tensor dimension.

When the tensor format is NCHW/NCDHW, the following additional restrictions apply:

* Upsampling is not supported.
* `Int64_t` indices are not supported.
* Only supports symmetric padding using the prepadding backend API.

There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

The following downsampling modes are supported:

* `CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING`
* `CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING`
* `CUDNN_RESAMPLE_MAXPOOL`

| Attribute                                 | Average Pooling    | Max Pooling         |
| ----------------------------------------- | ------------------ | ------------------- |
| `CUDNN_ATTR_RESAMPLE_PADDING_MODE`        | `CUDNN_ZERO_PAD`   | `CUDNN_NEG_INF_PAD` |
| `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA` | `1.0`              | `1.0`               |
| `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA`  | `0.0`              | `0.0`               |
| `CUDNN_ATTR_RESAMPLE_COMP_TYPE`           | `CUDNN_DATA_FLOAT` | `CUDNN_DATA_FLOAT`  |

For the upsampling modes, `CUDNN_RESAMPLE_NEAREST` is not supported for any combination of parameters. `CUDNN_RESAMPLE_BILINEAR` has the following support specifications.

| Attribute                                                                                             | Bilinear                           |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Input dimensions                                                                                      | Equal to `0.5 x` output dimensions |
| `CUDNN_ATTR_RESAMPLE_PRE_PADDINGS`                                                                    | `0.5`                              |
| `CUDNN_ATTR_RESAMPLE_POST_PADDINGS`                                                                   | `1`                                |
| `CUDNN_ATTR_RESAMPLE_STRIDES`                                                                         | `0.5`                              |
| `CUDNN_ATTR_RESAMPLE_WINDOW_DIMS`                                                                     | `2`                                |
| Data type for `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC` and `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC` | `CUDNN_DATA_FLOAT`                 |
| `CUDNN_ATTR_RESAMPLE_COMP_TYPE`                                                                       | `CUDNN_DATA_FLOAT`                 |
| `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA`                                                             | `1.0`                              |
| `CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA`                                                              | `0.0`                              |
| `CUDNN_ATTR_RESAMPLE_PADDING_MODE`                                                                    | `CUDNN_EDGE_VAL_PAD`               |

##### Resampling Index Tensor Dump for Training

For max-pooling resampling mode, an index tensor can be provided to be used as a mask for backpropagation.

Values in the index tensors are:

* Zero-indexed row-major position of maximum value of input tensor in the resampling window.
* In case of multiple input pixels with maximum value, the first index in a left-to-right top-to-bottom scan is selected.

An example of index element selection:

![Values in the Index Tensors](/cudnn/_fern-files/_img/493c156b9099a5510ad9b2e8abb6700f0d9a5cd452a1eac237ad260c648c1a09.webp)

Select an appropriate element size for the index tensor. As a reference, any element size such that the maximum zero-indexed window position fits should be sufficient.

##### ResampleBwd

This operation represents backward resampling of the spatial dimensions of an output response to a desired value. Resampling is supported in both directions, upsampling and downsampling. Backwards downsampling represents the standard operation of backward pooling, commonly used in convolutional neural networks. Refer to the [CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-resample-bwd-descriptor) section for more information and general constraints.

The following are constraints for Resample backward operations, in addition to the general constraints listed above, and any constraints listed in the [Support Surface](/cudnn/latest/developer/graph-api#support-surface) section, in relation to other operations. Note that these additional constraints only apply when Resample backward operations are used in the runtime fusion engines.

We allow a choice amongst four modes for resample. All modes have the following common support specifications:

* Supported layout: NHWC or NDHWC, NCHW or NCDHW
* Spatial dimensions supported: 2 or 3
* Input dimensions supported: 4 or 5

For layout NHWC or NDHWC:

* The index tensor should be provided for only max pooling mode, and should adhere to the format described in the [Resampling Index Tensor Dump for Training](/cudnn/latest/developer/graph-api#resampling-index-tensor-dump-for-training) section.
* The index tensor dimensions should be equal to the input gradient tensor dimensions.

For layout NCHW or NCDHW:

* X, Y, and DY are required when max pooling mode is used.
* `Int64_t` indices are not supported.

There are some mode specific restrictions also. The following tables list the values that are allowed for particular parameters. For the parameters not listed, we allow any value which is mathematically correct.

The following backward downsampling modes are supported:

* `CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING`
* `CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING`
* `CUDNN_RESAMPLE_MAXPOOL`

| Attribute                                 | Average Pooling    | Max Pooling         |
| ----------------------------------------- | ------------------ | ------------------- |
| `CUDNN_ATTR_RESAMPLE_PADDING_MODE`        | `CUDNN_ZERO_PAD`   | `CUDNN_NEG_INF_PAD` |
| `CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA` | `1.0`              | `1.0`               |
| `CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA`  | `0.0`              | `0.0`               |
| `CUDNN_ATTR_RESAMPLE_COMP_TYPE`           | `CUDNN_DATA_FLOAT` | `CUDNN_DATA_FLOAT`  |

Backward upsampling modes are currently not supported.

#### Examples of Supported Patterns

The following sections provide examples of supported patterns, in order of increasing complexity. We employ the same color scheme as in the overall pattern to aid in identifying the structure of g1 (blue) and g2 (purple).

For illustration purposes, we abbreviated the operations used. For a full mapping to the actual backend descriptors, refer to the [Mapping with Backend Descriptors](/cudnn/latest/developer/graph-api#mapping-with-backend-descriptors).

##### Single Operation

The following example illustrates a convolution operation without any operations before or after it. This means, g1 and g2, are empty graphs.

![Runtime Fusion Engines with a Single Operation](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/7184f329ac8d6925cbe6fe56296832525d8ccbfbae21c1dc35b3407f3169bdfa/_dot_dot_/images/example_conv.webp)

##### Pointwise Operations After Convolution 1

In this example, g2 consists of a sequential set of two `Pointwise` operations after the convolution.

![ConvolutionFwd Followed by a DAG with Two Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/6675723db58116407caa2c1c66fa12b6989b9a0488407c3ca60269e89a064a90/_dot_dot_/images/example_conv_pw.webp)

##### Pointwise Operations After Convolution 2

Similar to the previous example, g2 consists of a sequential set of multiple `Pointwise` operations.

![ConvolutionFwd Followed by a DAG with Three Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/e752d4b4169ff0a0fe28577b5e634ab8663dda32f0422619d4a378791e33b84a/_dot_dot_/images/mxnet.webp)

##### Pointwise Operations Before Matrix Multiplication

`Pointwise` operations can also precede a convolution or matrix multiplication, that is, g1 is composed of `Pointwise` operations.

![Matmul Preceded by a DAG with Two Operations](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/3ee443a0e102cd63b91b89d61b2233920cbd7feb23b595587da763e1b0ff1ba8/_dot_dot_/images/matmul.webp)

##### Convolution Producer Node in Middle of DAG

The following pattern shows g1 as a DAG of `Pointwise` operations feeding into a convolution. In addition, g2 is a DAG consisting of two `Pointwise` operations. Note that the convolution is being consumed in the middle of g2 as opposed to g2 first node. This is a valid pattern.

![Fusion of Operations Before and After the ConvolutionFwd operation. In addition, we Observe that the Output of ConvolutionFwd can Feed Anywhere in g2.](/cudnn/_fern-files/nvidia-cudnn.docs.buildwithfern.com/086091a485e0dd0337f6bef6e66cc887ad5ecae7476f58d1a5334324f75bfefb/_dot_dot_/images/conv_DAG.webp)

##### Mixed Input Precision Matmul and Convolution

Mixed input precision for matmuls and convolutions is implemented as a special case of mainloop fusion. Inputs may have different data types and will be converted to the desired data types serving as the inputs of the `matmul` or `convolution` operation by a `Pointwise:Identity` operation. The following pattern shows g1 as a DAG of `Pointwise:Identity` operation converting the input data type of tensor A into a `matmul` operation. This is a valid pattern.

![Mixed Precision matmul](/cudnn/_fern-files/_img/b81960bf3c482013ba612bcdb0618fd9e30ca1654facf162aa5057c504f10045.webp)

#### Normalizations

Layer Norm, RMS Norm, and Adaptive Layer Norm fusion patterns are supported using general runtime compiled engines.

##### NormalizationForward

`NormalizationForward` computes the normalization output `Y` from the input `X`. This operation is used in both the inference and training phase. The phases are distinguished by the attribute `CUDNN_ATTR_OPERATION_NORM_FWD_PHASE`.

![NormalizationForward Engine](/cudnn/_fern-files/_img/02f75cc5fdd972c2a5da5eb87359726d5fffa58e756695746ead9b1228b41d15.webp)

This operation supports different normalization modes which are set by the attribute `CUDNN_ATTR_OPERATION_NORM_FWD_MODE`.

For prologue fusion, g1 is a directed linear graph that can consist of zero or any number of the `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` operations.

For epilogue fusion, g2 is a directed linear graph that can consist of zero or any number of the `CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR` operations.

| Node and Other Attributes                         | Layer Normalization Forward                                                                          | RMS Normalization Forward                                                                            | Adaptive Layer Normalization Forward                                                                 |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | - | ----------------------------------------------------------- | ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ----------------------------------------------------------- | ----------------------- | ---------------------------------------------------------------------------------------------------------- |
| `operation`                                       | `normFwd`                                                                                            | `normFwd`                                                                                            | `normFwd`                                                                                            |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| `X`                                               |                                                                                                      | input                                                                                                | data type: input type                                                                                | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (for example,  \[N, C, H, W] where N’ = N and D’ = C, H, W)                |   | input                                                       | data type: input type   | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (for example, \[N, C, H, W] where N’ = N and D’ = C, H, W)                 |                         | input                                                       | data type: input type   | 3 dims \[B, S, D] or \[S, B, D] where mean and standard deviation are calculated over the last D dimension |
| `Mean`                                            |                                                                                                      | output (only applicable to fmode `CUDNN_NORM_FWD_TRAINING`)                                          | data type: compute type                                                                              | 2-5 dims \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)                                   |   | N/A                                                         |                         | output (only applicable to fmode `CUDNN_NORM_FWD_TRAINING`)                                                                                                                | data type: compute type | 3 dims \[B, S, 1]                                           |                         |                                                                                                            |
| `InvVariance`                                     |                                                                                                      | output (only applicable to fmode `CUDNN_NORM_FWD_TRAINING`)                                          | data type: compute type                                                                              | 2-5 dims  \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)                                  |   | output (only applicable to fmode `CUDNN_NORM_FWD_TRAINING`) | data type: compute type | 2-5 dims  \[N’, 1,…] where 1 is repeated dim(D’) times (e.g. \[N, 1, 1, 1] where N’ = N, D’= C, H, W and 1 is repeated dim(D’) = 3 times)                                  |                         | output (only applicable to fmode `CUDNN_NORM_FWD_TRAINING`) | data type: compute type | 3 dims \[B, S, 1]                                                                                          |
| `Scale`                                           |                                                                                                      | input weight (optional)                                                                              | data type: weight type                                                                               | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)                                    |   | input weight (optional)                                     | data type: weight type  | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)                                    |                         | input weight                                                | data type: weight type  | 3 dims \[B, 1, D] if X is \[B, S, D] or \[1, B, D] if X is \[S, B, D]                                      |
| `Bias`                                            |                                                                                                      | input weight (optional)                                                                              | data type: weight type                                                                               | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)                                    |   | input weight (optional)                                     | data type: weight type  | 2-5 dims \[1,…, D’] where 1 is repeated dim(N’) times (e.g. \[1, C, H, W] where N’ = N, D’= C, H, W and 1 is repeated dim(N’) = 1 time)                                    |                         | input weight (optional)                                     | data type: weight type  | 3 dims \[B, 1, D] if X is \[B, S, D] or \[1, B, D] if X is \[S, B, D]                                      |
| `Y`                                               |                                                                                                      | output                                                                                               | data type: output type                                                                               | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W)                         |   | output                                                      | data type: output type  | 2-5 dims \[N’, D’] where mean and standard deviation are calculated over the last D’ dimensions (e.g. \[N, C, H, W] where N’ = N and D’ = C, H, W)                         |                         | output                                                      | data type: output type  | 3 dims \[B, S, D] or \[S, B, D] where mean and standard deviation are calculated over the last D dimension |
| `epsilonDesc`                                     |                                                                                                      | input                                                                                                | data type: constant                                                                                  | 2-5 dims \[1,…] where 1 is repeated dim(\[N’, D’]) times (e.g. \[1, 1, 1, 1] where N’ = N, D’ = C, H, W and 1 is repeated dims(\[N’, D’]) = dims(\[N, C, H, W]) = 4 times) |   | input                                                       | data type: constant     | 2-5 dims \[1,…] where 1 is repeated dim(\[N’, D’]) times (e.g. \[1, 1, 1, 1] where N’ = N, D’ = C, H, W and 1 is repeated dims(\[N’, D’]) = dims(\[N, C, H, W]) = 4 times) |                         | input                                                       | data type: constant     | 3 dims \[1, 1, 1]                                                                                          |
| `mode`                                            | `CUDNN_LAYER_NORM`                                                                                   | `CUDNN_RMS_NORM`                                                                                     | `CUDNN_ADA_LAYER_NORM`                                                                               |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported `fmode`                                 | `CUDNN_NORM_FWD_TRAINING`, `CUDNN_NORM_FWD_INFERENCE`                                                | `CUDNN_NORM_FWD_TRAINING`, `CUDNN_NORM_FWD_INFERENCE`                                                | `CUDNN_NORM_FWD_TRAINING`, `CUDNN_NORM_FWD_INFERENCE`                                                |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported data layout formats                     | NC(D)HW, N(D)HWC, Row-major, Column-major                                                            | NC(D)HW, N(D)HWC, Row-major, Column-major                                                            | NC(D)HW, N(D)HWC, Row-major, Column-major                                                            |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported input types                             | FP16, FP32, BF16                                                                                     | FP16, FP32, BF16                                                                                     | FP16, FP32, BF16                                                                                     |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported output types                            | FP8, FP16, FP32, BF16                                                                                | FP8, FP16, FP32, BF16                                                                                | FP8, FP16, FP32, BF16                                                                                |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported compute type                            | FP32                                                                                                 | FP32                                                                                                 | FP32                                                                                                 |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Supported weight types                            | FP16, FP32, FP32                                                                                     | FP16, FP32, BF16                                                                                     | FP16, FP32, BF16                                                                                     |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |
| Alignment requirements for input and output types | Minimum 16 bytes aligned, 128 bytes aligned for best performance on compute capability 9.0 or higher | Minimum 16 bytes aligned, 128 bytes aligned for best performance on compute capability 9.0 or higher | Minimum 16 bytes aligned, 128 bytes aligned for best performance on compute capability 9.0 or higher |                                                                                                                                                                            |   |                                                             |                         |                                                                                                                                                                            |                         |                                                             |                         |                                                                                                            |

---
上一篇：[[cuDNNlatest-DG-03-GraphApi]]｜索引：[[cuDNN/latest/DeveloperGuide/_index|索引]]｜下一篇：[[cuDNNlatest-DG-03-GraphApi-P3]]
