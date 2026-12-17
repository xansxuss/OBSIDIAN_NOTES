---
title: cuDNN 9.4.0 API Reference 02 - cudnn_graph Library（第 3/3 部分）
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/cudnn-graph-library.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 2 篇：cudnn_graph Library（第 3/3 部分）
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 2. cudnn_graph Library（第 3/3 部分）

> 官方頁面：API Reference › cudnn_graph Library（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


### CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR

Represents a pointwise operation that implements the equation Y = op(alpha1 * X) or Y = op(alpha1 * X, alpha2 * B) depending on the operation type. The actual type of operation represented by op() above depends on the CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR attribute in the descriptor. This operation descriptor supports operations with single-input single-output.

For a list of supported operations, refer to the cudnnPointwiseMode_t section.

For dual-input pointwise operations, broadcasting is assumed when a tensor dimension in one of the tensors is 1 while the other tensors corresponding dimension is not 1.

For three-input single-output pointwise operations, we do not support broadcasting in any tensor.

This opaque struct can be created with cudnnBackendCreateDescriptor() (CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR).

Attributes

- **`CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR`**：Sets the descriptor containing the mathematical settings of the pointwise operation. This attribute is required.
- **`CUDNN_ATTR_OPERATION_POINTWISE_XDESC`**：Sets the descriptor for the input tensor X. This attribute is required for pointwise mathematical functions or activation forward propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_BDESC`**：If the operation requires two inputs, such as add or multiply, this attribute sets the second input tensor B. If the operation requires only 1 input, this field is not used and should not be set.
- **`CUDNN_ATTR_OPERATION_POINTWISE_YDESC`**：Sets the descriptor for the output tensor Y. This attribute is required for pointwise mathematical functions or activation forward propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_TDESC`**：Sets the descriptor for the tensor T. This attribute is required for CUDNN_ATTR_POINTWISE_MODE set to CUDNN_POINTWISE_BINARY_SELECT and acts as the mask based on which the selection is done.
- **`CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1`**：Sets the scalar alpha1 value in the equation. Can be in float or half. This attribute is optional, if not set, the default value is 1.0.
- **`CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2`**：If the operation requires 2 inputs, such as add or multiply. This attribute sets the scalar alpha2 value in the equation. Can be in float or half. This attribute is optional, if not set, the default value is 1.0. If the operation requires o…
- **`CUDNN_ATTR_OPERATION_POINTWISE_DXDESC`**：Sets the descriptor for the output tensor dX. This attribute is required for pointwise activation back propagation computations.
- **`CUDNN_ATTR_OPERATION_POINTWISE_DYDESC`**：Sets the descriptor for the input tensor dY. This attribute is required for pointwise activation back propagation computations.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The number of dimensions do not match between the input and output tensors. The input/output tensor dimensions do not agree with the above described automatic…
- The number of dimensions do not match between the input and output tensors.
- The input/output tensor dimensions do not agree with the above described automatic broadcasting rules.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR

The cuDNN backend reduction operation descriptor represents an operation node that implements reducing values of an input tensor X in one or more dimensions to get an output tensor Y. The math operation and compute data type used for reducing tensor values is specified via CUDNN_ATTR_OPERATION_REDUCTION_DESC.

This operation descriptor can be created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR, &desc).

The output tensor Y should be the size as that of input tensor X, except dimensions where its size is 1.

There is a special use case for Grouped Query Attention and Multi Query Attention in cuDNN Fused Flash Attention where some dimensions in the output tensor Y can also be factors of the corresponding dimensions in the input tensor X.

Attributes

Attributes of a cuDNN backend reduction descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATION_REDUCTION_:

- **`CUDNN_ATTR_OPERATION_REDUCTION_XDESC`**：The matrix X descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_REDUCTION_YDESC`**：The matrix Y descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_REDUCTION_DESC`**：The reduction operation descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
Finalization

In the finalization of the reduction operation, the dimensions of tensors X and Y are checked to ensure that they satisfy the requirements of the reduction operation.

cudnnBackendFinalize() with a CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. For example, the dimensions of the tensors X and Y do not satisfy the requirements of the reduction operation.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR, &desc); the cuDNN backend resample backward operation descriptor specifies an operation node for backward resampling. It computes the input tensor gradient dx from output tensor gradient dy with backward resampling done according to CUDNN_ATTR_RESAMPLE_MODE with output scaling \(\alpha\)…

Attributes

- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC`**：Resample operation descriptor (CUDNN_BACKEND_RESAMPLE_DESCRIPTOR) instance contains metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RESAMPLE_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RESAMPLE_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC`**：Input tensor gradient descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC`**：Output tensor gradient descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC`**：Tensor containing maxpool or nearest neighbor resampling indices to be used in backprop. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA`**：Sets the alpha parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 1.0.
- CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element.
- Optional attribute.
- Default value is 1.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA`**：Sets the beta parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 0.0.
- CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element.
- Optional attribute.
- Default value is 0.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC`**：Input tensor X descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute. Required for NCHW layout.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- Required for NCHW layout.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC`**：Input tensor Y descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute. Required for NCHW layout.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- Required for NCHW layout.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The output shape calculated based on the padding and strides does not match the given output tensor dimensions. The shape of YDESC and IDXDESC (if given) do no…
- The output shape calculated based on the padding and strides does not match the given output tensor dimensions.
- The shape of YDESC and IDXDESC (if given) do not match.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR, &desc); the cuDNN backend resample forward operation descriptor specifies an operation node for forward resampling. It computes the output tensor y of image tensor x resampled according to CUDNN_ATTR_RESAMPLE_MODE, with output scaling \(\alpha\) and residual add with \(\beta\) scaling.

The resampling mode acts independently on each spatial dimension. For spatial dimension i, the output spatial dimension size y_i can be calculated by combining input image’s spatial dimension size x_i, post padding post_i, pre padding pre_i, stride s_i, and window size w_i as: y_i = 1+(x_i + post_i + pre_i - w_i) / s_i

Attributes

- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC`**：Resample operation descriptor (CUDNN_BACKEND_RESAMPLE_DESCRIPTOR) instance contains metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RESAMPLE_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RESAMPLE_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC`**：Input tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC`**：Output tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC`**：Tensor containing maxpool or nearest neighbor resampling indices to be used in backprop. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute (primarily used for use cases involvi…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute (primarily used for use cases involving training).
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA`**：Sets the alpha parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 1.0.
- CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element.
- Optional attribute.
- Default value is 1.0.
- **`CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA`**：Sets the beta parameter used in blending. CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element. Optional attribute. Default value is 0.0.
- CUDNN_TYPE_DOUBLE or CUDNN_TYPE_FLOAT; one element.
- Optional attribute.
- Default value is 0.0.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered. Some examples include: The output shape calculated based on the padding and strides does not match the given output tensor dimensions. The shape of the YDESC and IDXDESC (if given) d…
- The output shape calculated based on the padding and strides does not match the given output tensor dimensions.
- The shape of the YDESC and IDXDESC (if given) do not match.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR, &desc); the cuDNN backend Rng operation descriptor specifies an operation node for generating a tensor with random numbers based on the probability distribution specified in the Rng descriptor.

The random numbers are generated using a Philox random number generator (RNG) as described in Pytorch. The Philox object takes a seed value, a subsequence for starting the generation, and an offset for the subsequence. Seed and offset can be set by using the attributes. The subsequence is internally set, to ensure independent random numbers.

Attributes

- **`CUDNN_ATTR_OPERATION_RNG_DESC`**：Rng descriptor (CUDNN_BACKEND_RNG_DESCRIPTOR) instance containing metadata about the operation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RNG_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_RNG_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RNG_YDESC`**：Output tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_RNG_SEED`**：Sets the seed for the random number generator which creates the Y tensor. It can be a host INT64 value or a backend descriptor binded to a value on the device. Only supports a tensor with all dimensions set to 1 and all strides set to 1. CU…
- CUDNN_TYPE_INT64; one element or CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- Default value is 0.
- **`CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC`**：Tensor descriptor for the offset used in the RNG Philox object. Only supports a tensor with all dimensions set to 1 and all strides set to 1. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Req…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC or CUDNN_ATTR_OPERATION_RNG_SEED do not have all dimensions and strides set to 1.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR, &desc); the cuDNN backend Paged_cache_load operation descriptor is used with a fused flash attention fprop graph, and specifies an operation node for reconstructing the k- or v-cache.

The k/v-cache is reconstructed by using a page table tensor to look up the location of a specific sequence ID in a non-contiguous container tensor. Storing a k/v-cache non-contiguously enables efficient memory management by avoiding fragmentation. For more information, refer to the Paged Attention paper.

Attributes

- **`CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_YDESC`**：Virtual output tensor descriptor, containing the reconstructed k/v-cache. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_CONTAINER_DESC`**：A non-virtual tensor descriptor with dimensions [num_blocks,H,block_size,D] containing the k/v-cache. The k/v-cache is divided into num_blocks of [H,block_size,D] tensors, where block_size is a parameter chosen by the user. A smaller block_…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_PAGE_TABLE_DESC`**：A non-virtual tensor descriptor of dimensions [B,1,ceil(max_seq_size/block_size),1] pointing to the lookup table. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Datatype: INT32 Required attrib…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Datatype: INT32
- Required attribute.
- **`CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_SEQUENCE_DESC`**：A non-virtual [B,1,1,1] tensor descriptor indicates which sequence numbers from the k/v-cache are requested. For each batch, all items from the container will be copied from sequence 0 to sequence number 1. CUDNN_TYPE_BACKEND_DESCRIPTOR; on…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Datatype: INT32 or INT64
- Sequence numbers are in the interval [1, max_seq_size]
- Required attribute.
Finalization

In the finalization stage, the attributes are cross-checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Types or dimensions of one or more of the input/output tensors are invalid.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR, &desc); the cuDNN backend signal operation descriptor specifies an operation node for updating or waiting on a flag variable. Signaling operations can be used to communicate between cuDNN operation graphs, even with operation graphs in another GPU.

This operation, to connect to other nodes in the graph, also has a pass-through input tensor, which is not operated on and is just passed along to the output tensor. This mandatory pass-through input tensor helps in determining the predecessor node after which the signal operation should be executed. The optional output tensor helps in determining the successor node before whic…

Attributes

- **`CUDNN_ATTR_OPERATION_SIGNAL_MODE`**：The signaling mode to use. CUDNN_TYPE_SIGNAL_MODE Required attribute.
- CUDNN_TYPE_SIGNAL_MODE
- Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_FLAGDESC`**：Flag tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_VALUE`**：The scalar value to compare or update the flag variable with. CUDNN_TYPE_INT64 Required attribute.
- CUDNN_TYPE_INT64
- Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_XDESC`**：A pass-through input tensor to enable connecting this signal operation to other nodes in the graph. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_SIGNAL_YDESC`**：The output tensor for the pass-through input tensor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
Finalization

In the finalization stage, the attributes are cross checked to make sure there are no conflicts. The status below may be returned:

- **`CUDNN_STATUS_BAD_PARAM`**：Invalid or inconsistent attribute values are encountered.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR, &desc); the cuDNN backend bn_finalize statistics operation descriptor specifies an operation node for the batch norm finalize operation.

In ResNet like models, a common technique to fuse batch norm with convolutions would involve splitting the batch norm operation into three parts - genStats, finalize, and apply (pointwise, scale, and bias). The genStats operation is usually fused with the convolution operation that precedes the batch norm while the apply is fused with the ReLU and convolution that follows the b…

Attributes

- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_STATS_MODE`**：Sets inference or training mode for the bn_finalize operation. CUDNN_TYPE_BN_FINALIZE_STATS_MODE; one element. Required attribute.
- CUDNN_TYPE_BN_FINALIZE_STATS_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_MATH_PREC`**：Math precision of the computation. Required attribute.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_Y_SUM_DESC`**：Input sum tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_Y_SQ_SUM_DESC`**：Input square sum tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_SCALE_DESC`**：Batch norm input scale tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_BIAS_DESC`**：Batch norm input bias tensor descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_PREV_RUNNING_MEAN_DESC`**：Batch norm input running mean descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_PREV_RUNNING_VAR_DESC`**：Batch norm input running variance descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_UPDATED_RUNNING_MEAN_DESC`**：Batch norm output running mean descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_UPDATED_RUNNING_VAR_DESC`**：Batch norm output running variance descriptor. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Optional attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Optional attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_SAVED_MEAN_DESC`**：Batch norm output saved mean tensor descriptor. This is computed from the sum input that’s fed in from the preceding genStats operation. Storing out the saved mean helps avoid recomputation in the backpropagation phase. CUDNN_TYPE_BACKEND_D…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_SAVED_INV_STD_DESC`**：Batch norm output inverse standard deviation tensor descriptor. This is computed from the sum and sqm sums input that’s fed in from the preceding genStats operation. Storing out the saved inv standard deviations helps avoid recomputation in…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_EQ_SCALE_DESC`**：Output tensor descriptor for the equivalent scale tensor. The equivalent scale tensor is typically fed as input to the batch norm apply computation (pointwise, scale, and bias) that follows the batch norm finalize operation. CUDNN_TYPE_BACK…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_EQ_BIAS_DESC`**：Output tensor descriptor for the equivalent bias tensor. The equivalent bias tensor is typically fed as input to the batch norm apply computation (pointwise, scale, and bias) that follows the batch norm finalize operation. CUDNN_TYPE_BACKEN…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_ACCUM_COUNT_DESC`**：Scalar input tensor descriptor representing the number of elements accumulated over while calculating the sum and sqsum inputs. The count usually equals N*H*W in case of batch norm. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor t…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_EPSILON_DESC`**：Scalar input tensor descriptor for the epsilon value used in batch norm variance calculation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATION_BN_FINALIZE_EXP_AVERAGE_FACTOR_DESC`**：Scalar input tensor descriptor for the exponential average value used in batch norm running stats calculation. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element of descriptor type CUDNN_BACKEND_TENSOR_DESCRIPTOR.
- Required attribute.

### CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR

Created with descriptor type value CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, cuDNN backend operation graph descriptor describes an operation graph, a small network of one or more operations connected by virtual tensors. Operation graph defines users’ computation case or mathematical expression that they wish to compute.

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_OPERATIONGRAPH_:

- **`CUDNN_ATTR_OPERATIONGRAPH_HANDLE`**：A cuDNN handle. CUDNN_TYPE_HANDLE; one element. Required attribute.
- CUDNN_TYPE_HANDLE; one element.
- Required attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_OPS`**：Operation nodes to form the operation graph. CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_OPERATION_*_DESCRIPTOR. Required attribute.
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one or more elements of descriptor type CUDNN_BACKEND_OPERATION_*_DESCRIPTOR.
- Required attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT`**：The number of engines to support the operation graph. CUDNN_TYPE_INT64; one element. Read-only attribute.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- **`CUDNN_ATTR_OPERATIONGRAPH_ENGINE_SUPPORTED_COUNT`**：The number of engines that support the operation graph. CUDNN_TYPE_INT64; one element. Read-only attribute. Currently unsupported. Placeholder for future implementation.
- CUDNN_TYPE_INT64; one element.
- Read-only attribute.
- Currently unsupported. Placeholder for future implementation.
- **`CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED`**：Whether dynamic shape is enabled for the operation graph. The rest of the backend API will treat the graph as a dynamic shape graph and enable this feature. CUDNN_TYPE_BOOLEAN; one element.
- CUDNN_TYPE_BOOLEAN; one element.
Finalization

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. Some examples include: One of the backend descriptors in CUDNN_ATTR_OPERATIONGRAPH_OPS is not finalized. The value CUDNN_ATTR_OPERATIONGRAPH_HANDLE is not a valid cuDNN handle.
- One of the backend descriptors in CUDNN_ATTR_OPERATIONGRAPH_OPS is not finalized.
- The value CUDNN_ATTR_OPERATIONGRAPH_HANDLE is not a valid cuDNN handle.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. For example, the combination of operations of attribute CUDNN_ATTR_OPERATIONGRAPH_OPS is not supported.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_POINTWISE_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, &desc); the cuDNN backend pointwise descriptor specifies the parameters for a pointwise operator like mode, math precision, nan propagation, and so on.

Attributes

Attributes of a cuDNN backend convolution descriptor are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_POINTWISE_:

- **`CUDNN_ATTR_POINTWISE_MODE`**：Mode of the pointwise operation. CUDNN_TYPE_POINTWISE_MODE; one element. Required attribute.
- CUDNN_TYPE_POINTWISE_MODE; one element.
- Required attribute.
- **`CUDNN_ATTR_POINTWISE_MATH_PREC`**：The math precision of the computation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- CUDNN_TYPE_DATA_TYPE; one element.
- Required attribute.
- **`CUDNN_ATTR_POINTWISE_NAN_PROPAGATION`**：Specifies a method by which to propagate NaNs. CUDNN_TYPE_NAN_PROPOGATION; one element. Required only for comparison based pointwise modes, like ReLU. Current support only includes enum value CUDNN_PROPAGATE_NAN. Default value is CUDNN_NOT_…
- CUDNN_TYPE_NAN_PROPOGATION; one element.
- Required only for comparison based pointwise modes, like ReLU.
- Current support only includes enum value CUDNN_PROPAGATE_NAN.
- Default value is CUDNN_NOT_PROPAGATE_NAN.
- **`CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP`**：Sets the lower clip value for ReLU. If (value < lower_clip) value = lower_clip + lower_clip_slope * (value - lower_clip): CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is 0.0f.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is 0.0f.
- **`CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP`**：Sets the upper clip value for ReLU. If (value > upper_clip) value = upper_clip: CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is Numeric limit max.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is Numeric limit max.
- **`CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE`**：Sets the lower clip slope value for ReLU. If (value < lower_clip) value = lower_clip + lower_clip_slope * (value - lower_clip): CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is 0.0f.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is 0.0f.
- **`CUDNN_ATTR_POINTWISE_ELU_ALPHA`**：Sets the alpha value for ELU. If (value < 0.0) value = alpha * (e^value - 1.0): CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is 1.0f.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is 1.0f.
- **`CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA`**：Sets the beta value for softplus. If value = log (1 + e^(beta * value)) / beta: CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is 1.0f.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is 1.0f.
- **`CUDNN_ATTR_POINTWISE_SWISH_BETA`**：Sets the beta value for swish. If value = value / (1 + e^(-beta * value)): CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element. Default value is 1.0f.
- CUDNN_TYPE_DOUBLE/ CUDNN_TYPE_FLOAT; one element.
- Default value is 1.0f.
- **`CUDNN_ATTR_POINTWISE_AXIS`**：Sets the axis value for GEN_INDEX. The index will be generated for this axis. CUDNN_TYPE_INT64; one element. Default value is -1. Needs to lie between [0,input_dim_size-1]. For example, if your input has dimensions [N,C,H,W], the axis can b…
- CUDNN_TYPE_INT64; one element.
- Default value is -1.
- Needs to lie between [0,input_dim_size-1]. For example, if your input has dimensions [N,C,H,W], the axis can be set to anything in [0,3].
Finalization

cudnnBackendFinalize() with a CUDNN_BACKEND_POINTWISE_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_REDUCTION_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_REDUCTION_DESCRIPTOR, &desc); the cuDNN backend reduction descriptor specifies any metadata, including the math operation and compute data type, needed for the reduction operation.

Attributes

- **`CUDNN_ATTR_REDUCTION_OPERATOR`**：The math operation used for the reduction operation. CUDNN_TYPE_REDUCTION_OPERATOR_TYPE; one element. Required attribute.
- CUDNN_TYPE_REDUCTION_OPERATOR_TYPE; one element.
- Required attribute.
- **`CUDNN_ATTR_REDUCTION_COMP_TYPE`**：The compute precision used for the reduction operation. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- CUDNN_TYPE_DATA_TYPE; one element.
- Required attribute.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is CUDNN_BACKEND_REDUCTION_DESCRIPTOR are:

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. For example, CUDNN_ATTR_REDUCTION_OPERATOR is not set to either of CUDNN_REDUCE_TENSOR_ADD, CUDNN_REDUCE_TENSOR_MUL, CUDNN_REDUCE_TENSOR_MIN, or CUDNN_REDUCE_TENSOR_MAX.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_RESAMPLE_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_RESAMPLE_DESCRIPTOR, &desc); the cuDNN backend resample descriptor specifies the parameters for a resample operation (upsampling or downsampling) in both forward and backward propagation.

Attributes

- **`CUDNN_ATTR_RESAMPLE_MODE`**：Specifies mode of resampling, for example, average pool, nearest-neighbor, and so on. CUDNN_TYPE_RESAMPLE_MODE; one element. Default value is CUDNN_RESAMPLE_NEAREST.
- CUDNN_TYPE_RESAMPLE_MODE; one element.
- Default value is CUDNN_RESAMPLE_NEAREST.
- **`CUDNN_ATTR_RESAMPLE_COMP_TYPE`**：Compute data type for the resampling operator. CUDNN_TYPE_DATA_TYPE; one element. Default value is CUDNN_DATA_FLOAT.
- CUDNN_TYPE_DATA_TYPE; one element.
- Default value is CUDNN_DATA_FLOAT.
- **`CUDNN_ATTR_RESAMPLE_NAN_PROPAGATION`**：Specifies a method by which to propagate NaNs. CUDNN_TYPE_NAN_PROPAGATION; one element. Default value is CUDNN_NOT_PROPAGATE_NAN.
- CUDNN_TYPE_NAN_PROPAGATION; one element.
- Default value is CUDNN_NOT_PROPAGATE_NAN.
- **`CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS`**：Specifies the number of spatial dimensions to perform the resampling over. CUDNN_TYPE_INT64; one element. Required attribute.
- CUDNN_TYPE_INT64; one element.
- Required attribute.
- **`CUDNN_ATTR_RESAMPLE_PADDING_MODE`**：Specifies which values to use for padding. CUDNN_TYPE_PADDING_MODE; one element. Default value is CUDNN_ZERO_PAD.
- CUDNN_TYPE_PADDING_MODE; one element.
- Default value is CUDNN_ZERO_PAD.
- **`CUDNN_ATTR_RESAMPLE_STRIDES`**：Stride in each dimension for the kernel or filter. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2.
- Required attribute.
- **`CUDNN_ATTR_RESAMPLE_PRE_PADDINGS`**：Padding added to the beginning of the input tensor in each dimension. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2.
- Required attribute.
- **`CUDNN_ATTR_RESAMPLE_POST_PADDINGS`**：Padding added to the end of the input tensor in each dimension. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2.
- Required attribute.
- **`CUDNN_ATTR_RESAMPLE_WINDOW_DIMS`**：Spatial dimensions of filter. CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2. Required attribute.
- CUDNN_TYPE_INT64 or CUDNN_TYPE_FRACTION; at most CUDNN_MAX_DIMS - 2.
- Required attribute.
Finalization

The return values for cudnnBackendFinalize() when called with a CUDNN_BACKEND_RESAMPLE_DESCRIPTOR is:

- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. Some examples include: An elemCount argument for setting CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, and CUDNN_ATTR_RESAMPLE_POST_PADDINGS i…
- An elemCount argument for setting CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, CUDNN_ATTR_RESAMPLE_STRIDES, CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, and CUDNN_ATTR_RESAMPLE_POST_PADDINGS is not equal to the value set for CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS.
- CUDNN_ATTR_RESAMPLE_MODE is set to CUDNN_RESAMPLE_BILINEAR and any of the CUDNN_ATTR_RESAMPLE_WINDOW_DIMS are not set to 2.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_RNG_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_RNG_DESCRIPTOR, &desc); the cuDNN backend Rng descriptor specifies any metadata, including the probability distribution that will be used to generate the tensor and the distribution’s corresponding parameters.

Attributes

- **`CUDNN_ATTR_RNG_DISTRIBUTION`**：The probability distribution used for the rng operation. CUDNN_TYPE_RNG_DISTRIBUTION; one element. Default value is CUDNN_RNG_DISTRIBUTION_BERNOULLI.
- CUDNN_TYPE_RNG_DISTRIBUTION; one element.
- Default value is CUDNN_RNG_DISTRIBUTION_BERNOULLI.
- **`CUDNN_ATTR_RNG_NORMAL_DIST_MEAN`**：The mean value for the normal distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL. CUDNN_TYPE_DOUBLE; one element. Default value is -1.
- CUDNN_TYPE_DOUBLE; one element.
- Default value is -1.
- **`CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION`**：The standard deviation value for the normal distribution, used if CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL. CUDNN_TYPE_DOUBLE; one element. Default value is -1.
- CUDNN_TYPE_DOUBLE; one element.
- Default value is -1.
Finalization

Return values of cudnnBackendFinalize(desc) where desc is CUDNN_BACKEND_RNG_DESCRIPTOR are:

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. Some examples include: If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL and the standard deviation supplied is negative. If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_UNIFO…
- If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_NORMAL and the standard deviation supplied is negative.
- If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_UNIFORM and the maximum value of the range is lower than minimum value.
- If CUDNN_ATTR_RNG_DISTRIBUTION = CUDNN_RNG_DISTRIBUTION_BERNOULLI and the probability supplied is negative.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_TENSOR_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &desc); the cuDNN backend tensor allows users to specify the memory storage of a generic tensor. A tensor is identified by a unique identifier and described by its data type, its data byte-alignment requirements, and the extents and strides of its dimensions. Optionally, a tensor element can be vector in…

Attributes

Attributes of a cuDNN backend tensor descriptors are values of enumeration type cudnnBackendAttributeName_t with prefix CUDNN_ATTR_TENSOR_:

- **`CUDNN_ATTR_TENSOR_UNIQUE_ID`**：An integer that uniquely identifies the tensor. CUDNN_TYPE_INT64; one element. Required attribute.
- CUDNN_TYPE_INT64; one element.
- Required attribute.
- **`CUDNN_ATTR_TENSOR_DATA_TYPE`**：Data type of tensor. CUDNN_TYPE_DATA_TYPE; one element. Required attribute.
- CUDNN_TYPE_DATA_TYPE; one element.
- Required attribute.
- **`CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT`**：Byte alignment of pointers for this tensor. CUDNN_TYPE_INT64; one element. Required attribute.
- CUDNN_TYPE_INT64; one element.
- Required attribute.
- **`CUDNN_ATTR_TENSOR_DIMENSIONS`**：Tensor dimensions. CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements.
- Required attribute.
- **`CUDNN_ATTR_TENSOR_STRIDES`**：Tensor strides. CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements. Required attribute.
- CUDNN_TYPE_INT64; at most CUDNN_MAX_DIMS elements.
- Required attribute.
- **`CUDNN_ATTR_TENSOR_VECTOR_COUNT`**：Size of vectorization. CUDNN_TYPE_INT64; one element. Default value is 1.
- CUDNN_TYPE_INT64; one element.
- Default value is 1.
- **`CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION`**：Index of the vectorized dimension. CUDNN_TYPE_INT64; one element. Required to be set before finalization if CUDNN_ATTR_TENSOR_VECTOR_COUNT is set to a value different than its default; otherwise it’s ignored.
- CUDNN_TYPE_INT64; one element.
- Required to be set before finalization if CUDNN_ATTR_TENSOR_VECTOR_COUNT is set to a value different than its default; otherwise it’s ignored.
- **`CUDNN_ATTR_TENSOR_IS_VIRTUAL`**：Indicates whether the tensor is virtual. A virtual tensor is an intermediate tensor in the operation graph that exists in transient and not read from or written to in global device memory. CUDNN_TYPE_BOOLEAN; one element. Default value is f…
- CUDNN_TYPE_BOOLEAN; one element.
- Default value is false.
- **`CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC`**：A ragged tensor, that is, a tensor with nested variable length lists as inner dimensions, will have another tensor called the ragged offset descriptor that contains offsets in memory to the next variable length list. CUDNN_TYPE_BACKEND_DESC…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element.
- Default value is None.
Finalization

cudnnBackendFinalize() with a CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR can have the following return values:

- **`CUDNN_STATUS_BAD_PARAM`**：An invalid attribute value was encountered. Some examples include: Any of the tensor dimensions or strides is not positive. The value of the tensor alignment attribute is not divisible by the size of the data type.
- Any of the tensor dimensions or strides is not positive.
- The value of the tensor alignment attribute is not divisible by the size of the data type.
- **`CUDNN_STATUS_NOT_SUPPORTED`**：An unsupported attribute value was encountered. Some examples include: The data type attribute is CUDNN_DATA_INT8x4, CUDNN_DATA_UINT8x4, or CUDNN_DATA_INT8x32. The data type attribute is CUDNN_DATA_INT8 and CUDNN_ATTR_TENSOR_VECTOR_COUNT va…
- The data type attribute is CUDNN_DATA_INT8x4, CUDNN_DATA_UINT8x4, or CUDNN_DATA_INT8x32.
- The data type attribute is CUDNN_DATA_INT8 and CUDNN_ATTR_TENSOR_VECTOR_COUNT value is not 1, 4, or 32.
- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &desc); the cuDNN backend variant pack plan allows users to set up pointers to device buffers to various non-virtual tensors, identified by unique identifiers, of the operation graph, workspace, and computation intermediates.

Attributes

- **`CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS`**：A unique identifier of tensor for each data pointer. CUDNN_TYPE_INT64; zero of more elements. Required attribute.
- CUDNN_TYPE_INT64; zero of more elements.
- Required attribute.
- **`CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS`**：Tensor data device pointers. CUDNN_TYPE_VOID_PTR; zero or more elements. Required attribute.
- CUDNN_TYPE_VOID_PTR; zero or more elements.
- Required attribute.
- **`CUDNN_ATTR_VARIANT_PACK_INTERMEDIATES`**：Intermediate device pointers. CUDNN_TYPE_VOID_PTR; zero or more elements. Currently unsupported. Placeholder for future implementation.
- CUDNN_TYPE_VOID_PTR; zero or more elements.
- Currently unsupported. Placeholder for future implementation.
- **`CUDNN_ATTR_VARIANT_PACK_WORKSPACE`**：Workspace to device pointer. CUDNN_TYPE_VOID_PTR; one element. Required attribute.
- CUDNN_TYPE_VOID_PTR; one element.
- Required attribute.
Finalization

The return values for cudnnBackendFinalize() when called with a cuDNN backend variant pack descriptor is:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

### CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR

Created with cudnnBackendCreateDescriptor(CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR, &desc); the cuDNN backend kernel cache helps significantly reduce execution plan finalizing time for use cases that have same-topology dynamic shape operation graph by binding the previously compiled applicable kernel to the execution plan instead of re-compiling a new one from scratch. This is use…

Attributes

- **`CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED`**：An attribute used to query whether a given engine config is cached. CUDNN_TYPE_BACKEND_DESCRIPTOR; one element. Read-only attribute using the cudnnBackendGetAttribute() API. The engine config in question is to be passed into this attribute…
- CUDNN_TYPE_BACKEND_DESCRIPTOR; one element.
- Read-only attribute using the cudnnBackendGetAttribute() API. The engine config in question is to be passed into this attribute as a constant input through arrayOfElements and the elementCount will serve as the resulting output, a value of…
- Required attribute.
Finalization

The return values for cudnnBackendFinalize() when called with a cuDNN backend variant pack descriptor are:

- **`CUDNN_STATUS_SUCCESS`**：The descriptor was finalized successfully.

## Use Cases

This section describes some typical use cases of the cuDNN backend API; for example, setting up a simple operation graph, setting up an engine config for that operation graph, and finally setting up an execution plan and executing it with data pointers set in a variant pack descriptor.

### Setting Up An Operation Graph For A Grouped Convolution

This use case creates an operation graph with a single grouped 3D convolution forward operation. It starts by setting up the input and output tensors, binding them to a convolution forward operation, and finally setting up an operation graph with a single node.

- Create tensor descriptors. cudnnBackendDescriptor_t xDesc; cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &xDesc); cudnnDataType_t dtype = CUDNN_DATA_FLOAT; cudnnBackendSetAttribute(xDesc, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_T…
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

...
```

- Repeat the above step for the convolution filter and output tensor descriptor. The six filter tensor dimensions are [g, k, c, t, r, s] and the six output tensor dimensions are [n, g, k, o, p, q], respectively. Below, when finalizing a convo…
- image: [n, g*c, d, h, w]
- filter: [g*k, c, t, r, s]
- response: [n, g*k, o, p, q]
- Create, set, and finalize a convolution operator descriptor. cudnnBackendDescriptor_t cDesc; int64_t nbDims = 3; cudnnDataType_t compType = CUDNN_DATA_FLOAT; cudnnConvolutionMode_t mode = CUDNN_CONVOLUTION; int64_t pad[] = {0, 0, 0}; int64_…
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
...
```

- Create, set, and finalize a convolution forward operation descriptor. cudnnBackendDescriptor_t fprop; float alpha = 1.0; float beta = 0.5; cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR, &fprop); cudnnBa…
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

- Create, set, and finalize an operation graph descriptor. cudnnBackendDescriptor_t op_graph; cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &op_graph); cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,…
```c
cudnnBackendDescriptor_t op_graph;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &op_graph);
cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &fprop);
cudnnBackendSetAttribute(op_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                        CUDNN_TYPE_HANDLE, 1, &handle);
cudnnBackendFinalize(op_graph);
```

### Setting Up An Engine Configuration

This use case describes the steps with which users can set up an engine config from a previously finalized operation graph. This is an example in which users would like to use the engine with CUDNN_ATTR_ENGINE_GLOBAL_INDEX 0 for this operation graph and does not set any performance knobs.

- Create, set, and finalize an engine descriptor. cudnnBackendDescriptor_t engine; cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine); cudnnBackendSetAttribute(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_…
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

- Create, set, and finalize an engine config descriptor. Obtain the workspace size from the engine config. cudnnBackendDescriptor_t engcfg; cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engcfg); cudnnBackendSetAttribute(en…
```c
cudnnBackendDescriptor_t engcfg;
cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engcfg);
cudnnBackendSetAttribute(engcfg, CUDNN_ATTR_ENGINECFG_ENGINE,
                        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
cudnnBackendFinalize(engcfg);

int64_t workspaceSize;
cudnnBackendGetAttribute(engcfg, CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE,
                        CUDNN_TYPE_INT64, 1, NULL, &workspaceSize);
```

### Setting Up And Executing A Plan

This use case describes the steps with which users set up an execution plan with a previously finalized engine config descriptor, set up the data pointer variant pack, and finally execute the plan.

- Create, set, and finalize an execution plan descriptor. Obtain workspace size to allocate. cudnnBackendDescriptor_t plan; cudnnBackendCreateDescriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan); cudnnBackendSetAttribute(plan, CUDNN_ATT…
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

- Create, set and finalize a variant pack descriptor. void *dev_ptrs[3] = {xData, wData, yData}; // device pointer int64_t uids[3] = {'x', 'w', 'y'}; void *workspace; cudnnBackendDescriptor_t varpack; cudnnBackendCreateDescriptor(CUDNN_BACKEN…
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

- Execute the plan with a variant pack. cudnnBackendExecute(handle, plan, varpack);
```c
cudnnBackendExecute(handle, plan, varpack);
```

---
上一篇：[[cuDNN940-API-Ch02-GraphLibrary-P2]]｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch03-OpsLibrary]]
