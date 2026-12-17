---
title: cuDNN 9.4.0 API Reference 01 - Backend API Overview
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/api/overview.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 API Reference 第 1 篇：Backend API Overview
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/API
tags:
  - cuDNN
  - nvidia
  - GPU
  - api
---

# 1. Backend API Overview

> 官方頁面：API Reference › Backend API Overview（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）

- 9.x 將函式庫拆為 `cudnn_graph`、`cudnn_ops`、`cudnn_cnn`、`cudnn_adv` 等並由 `libcudnn` 載入；舊 `*_infer`/`*_train` 分拆已合併。

The NVIDIA CUDA Deep Neural Network (cuDNN) library offers a context-based API that allows for easy multithreading and (optional) interoperability with CUDA streams. This API Reference lists the data types and API functions per sub-library.

The cuDNN version 9 library is reorganized into several sub-libraries. This new library structure separates legacy functionality (an imperative API with a fixed set of operations and fusion patterns in cuDNN version 7 and older) from the graph API (a declarative API, introduced in cuDNN version 8), as well as from the engine implementation. The graph API is now grouped into a s…

We recommend users to make API calls through the graph API, but the older shim layer (libcudnn.so) and legacy libraries (libcudnn_cnn.so, libcudnn_ops.so, libcudnn_adv.so) can still be directly used. The engine libraries (libcudnn_engines_precompiled.so, libcudnn_heuristic.so, and libcudnn_engines_runtime_compiled.so) contain necessary internal functionality to support the afor…

The API is split into the following libraries, each having corresponding header files in the include directory:

cudnn_graph

- This entity contains the API functions related to cuDNN context creation and destruction, a list of valid cuDNN backend descriptor types, a list of valid attributes, a subset of valid attribute values, and a full description of each backend…
- Engine and heuristics libraries (cudnn_engines_precompiled, cudnn_engines_runtime_compiled, and cudnn_heuristics) are loaded through dlopen by cudnn_graph, and provide implementations for the API in cudnn_graph. The main idea of separating…
cudnn_ops

- This entity contains the legacy API functions related to tensor descriptor management, tensor utility API functions, and common machine learning algorithms such as batch normalization, softmax, dropout, and so on. This library depends on cu…
cudnn_cnn

- This entity contains all legacy API functions related to convolutional neural networks. This library depends on cudnn_ops and cudnn_graph. The cudnn_engines_precompiled library must be present for cudnn_cnn to correctly load.
cudnn_adv

- This entity contains all other features and algorithms. This includes RNNs, CTC loss, and multihead attention. This library depends on cudnn_ops and cudnn_graph.

## Added, Deprecated, and Removed APIs

### API Changes for cuDNN 9.2.0

- Added APIs: CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR
- CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR
- Added Enums: CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED
- CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED
- CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE
- CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED
- Deprecated APIs: cudnnBackendInitialize()
- cudnnBackendInitialize()

### API Changes for cuDNN 9.1.0

- Added Enums: CUDNN_NUMERICAL_NOTE_STRICT_NAN_PROP CUDNN_POINTWISE_ATAN2 CUDNN_POINTWISE_CBRT CUDNN_POINTWISE_CLZ CUDNN_POINTWISE_IS_FINITE CUDNN_POINTWISE_POPC CUDNN_POINTWISE_ROUND_NEAREST_AFZ CUDNN_POINTWISE_ROUND_NEAREST_EVEN CUDNN_POINT…
- CUDNN_NUMERICAL_NOTE_STRICT_NAN_PROP
- CUDNN_POINTWISE_ATAN2
- CUDNN_POINTWISE_CBRT
- CUDNN_POINTWISE_CLZ
- CUDNN_POINTWISE_IS_FINITE
- CUDNN_POINTWISE_POPC
- CUDNN_POINTWISE_ROUND_NEAREST_AFZ
- CUDNN_POINTWISE_ROUND_NEAREST_EVEN
- CUDNN_POINTWISE_SHIFT_LEFT
- CUDNN_POINTWISE_SHIFT_RIGHT_ARITHMETIC
- CUDNN_POINTWISE_SHIFT_RIGHT_LOGICAL
- CUDNN_POINTWISE_XOR
- CUDNN_POINTWISE_AND
- CUDNN_POINTWISE_OR
- CUDNN_POINTWISE_NOT

### API Changes for cuDNN 9.0.0

- Added Environment Variables: CUDNN_LOGLEVEL_DB
- CUDNN_LOGLEVEL_DB
- Added Type: cudnnCTCGradMode_t
- cudnnCTCGradMode_t
- Added APIs: cudnnGetCTCLossDescriptor_v9() cudnnRNNGetClip_v9() cudnnRNNSetClip_v9() cudnnSetCTCLossDescriptor_v9() cudnnGetLastErrorString()
- cudnnGetCTCLossDescriptor_v9()
- cudnnRNNGetClip_v9()
- cudnnRNNSetClip_v9()
- cudnnSetCTCLossDescriptor_v9()
- cudnnGetLastErrorString()
- Added Enums: CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH CUDNN_STATUS_BAD_PARAM_NULL_POINTER CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED CUDNN_STATUS_BAD_PARAM_OUT_…
- CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH
- CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH
- CUDNN_STATUS_BAD_PARAM_NULL_POINTER
- CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER
- CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED
- CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND
- CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT
- CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH
- CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH
- CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES
- CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE
- CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN
- CUDNN_STATUS_NOT_SUPPORTED_SHAPE
- CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE
- CUDNN_STATUS_NOT_SUPPORTED_LAYOUT
- CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDA_DRIVER
- CUDNN_STATUS_NOT_SUPPORTED_INCOMPATIBLE_CUDART
- CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH
- CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING
- CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE
- CUDNN_STATUS_NOT_SUPPORTED_SHARED_MEMORY_INSUFFICIENT
- CUDNN_STATUS_NOT_SUPPORTED_PADDING
- CUDNN_STATUS_NOT_SUPPORTED_BAD_LAUNCH_PARAM
- CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED
- CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE
- CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED
- CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
- CUDNN_STATUS_INTERNAL_ERROR_BAD_LAUNCH_PARAM
- CUDNN_STATUS_INTERNAL_ERROR_TEXTURE_CREATION_FAILED
- CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER
- CUDNN_STATUS_EXECUTION_FAILED_CUBLAS
- CUDNN_STATUS_EXECUTION_FAILED_CUDART
- CUDNN_STATUS_EXECUTION_FAILED_CURAND
- Deprecated Environment Variables: CUDNN_LOGERR_DBG CUDNN_LOGWARN_DBG CUDNN_LOGINFO_DBG
- CUDNN_LOGERR_DBG
- CUDNN_LOGWARN_DBG
- CUDNN_LOGINFO_DBG
- Deprecated APIs: cudnnActivationBackward() cudnnActivationForward() cudnnAddTensor() cudnnBatchNormalizationBackward() cudnnBatchNormalizationBackwardEx() cudnnBatchNormalizationForwardInference() cudnnBatchNormalizationForwardTraining() cu…
- cudnnActivationBackward()
- cudnnActivationForward()
- cudnnAddTensor()
- cudnnBatchNormalizationBackward()
- cudnnBatchNormalizationBackwardEx()
- cudnnBatchNormalizationForwardInference()
- cudnnBatchNormalizationForwardTraining()
- cudnnBatchNormalizationForwardTrainingEx()
- cudnnConvolutionBackwardBias()
- cudnnConvolutionBackwardData()
- cudnnConvolutionBackwardFilter()
- cudnnConvolutionBiasActivationForward()
- cudnnConvolutionForward()
- cudnnCreateAttnDescriptor()
- cudnnCreateConvolutionDescriptor()
- cudnnCreateFilterDescriptor()
- cudnnCreateFusedOpsConstParamPack()
- cudnnCreateFusedOpsPlan()
- cudnnCreateFusedOpsVariantParamPack()
- cudnnCreateSeqDataDescriptor()
- cudnnCreateTensorTransformDescriptor()
- cudnnDestroyAttnDescriptor()
- cudnnDestroyConvolutionDescriptor()
- cudnnDestroyFilterDescriptor()
- cudnnDestroyFusedOpsConstParamPack()
- cudnnDestroyFusedOpsPlan()
- cudnnDestroyFusedOpsVariantParamPack()
- cudnnDestroySeqDataDescriptor()
- cudnnDestroyTensorTransformDescriptor()
- cudnnFindConvolutionBackwardDataAlgorithm()
- cudnnFindConvolutionBackwardDataAlgorithmEx()
- cudnnFindConvolutionBackwardFilterAlgorithm()
- cudnnFindConvolutionBackwardFilterAlgorithmEx()
- cudnnFindConvolutionForwardAlgorithm()
- cudnnFindConvolutionForwardAlgorithmEx()
- cudnnGetAttnDescriptor()
- cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize()
- cudnnGetBatchNormalizationTrainingExReserveSpaceSize()
- cudnnGetConvolution2dDescriptor()
- cudnnGetConvolution2dForwardOutputDim()
- cudnnGetConvolutionBackwardDataAlgorithm_v7()
- cudnnGetConvolutionBackwardDataAlgorithmMaxCount()
- cudnnGetConvolutionBackwardDataWorkspaceSize()
- cudnnGetConvolutionBackwardFilterAlgorithm_v7()
- cudnnGetConvolutionBackwardFilterAlgorithmMaxCount()
- cudnnGetConvolutionBackwardFilterWorkspaceSize()
- cudnnGetConvolutionForwardAlgorithm_v7()
- cudnnGetConvolutionForwardAlgorithmMaxCount()
- cudnnGetConvolutionForwardWorkspaceSize()
- cudnnGetConvolutionGroupCount()
- cudnnGetConvolutionMathType()
- cudnnGetConvolutionNdDescriptor()
- cudnnGetConvolutionNdForwardOutputDim()
- cudnnGetConvolutionReorderType()
- cudnnGetCTCLossDescriptor()
- cudnnGetCTCLossDescriptorEx()
- cudnnGetCTCLossDescriptor_v8()
- cudnnGetFilter4dDescriptor()
- cudnnGetFilterNdDescriptor()
- cudnnGetFilterSizeInBytes()
- cudnnGetMultiHeadAttnBuffers()
- cudnnGetMultiHeadAttnWeights()
- cudnnGetSeqDataDescriptor()
- cudnnGetTensorTransformDescriptor()
- cudnnIm2Col()
- cudnnInitTransformDest()
- cudnnMakeFusedOpsPlan()
- cudnnMultiHeadAttnBackwardData()
- cudnnMultiHeadAttnBackwardWeights()
- cudnnMultiHeadAttnForward()
- cudnnNormalizationBackward()
- cudnnNormalizationForwardInference()
- cudnnNormalizationForwardTraining()
- cudnnOpTensor()
- cudnnPoolingBackward()
- cudnnPoolingForward()
- cudnnReduceTensor()
- cudnnReorderFilterAndBias()
- cudnnRNNGetClip_v8()
- cudnnRNNSetClip_v8()
- cudnnScaleTensor()
- cudnnSetAttnDescriptor()
- cudnnSetConvolution2dDescriptor()
- cudnnSetConvolutionGroupCount()
- cudnnSetConvolutionMathType()
- cudnnSetConvolutionNdDescriptor()
- cudnnSetConvolutionReorderType()
- cudnnSetCTCLossDescriptor()
- cudnnSetCTCLossDescriptorEx()
- cudnnSetCTCLossDescriptor_v8()
- cudnnSetFilter4dDescriptor()
- cudnnSetFilterNdDescriptor()
- cudnnSetFusedOpsConstParamPackAttribute()
- cudnnSetFusedOpsVariantParamPackAttribute()
- cudnnSetSeqDataDescriptor()
- cudnnSetTensorTransformDescriptor()
- cudnnTransformFilter()
- cudnnTransformTensor()
- cudnnTransformTensorEx
- Deprecated Enums: CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA CUDNN_DATA_INT8x32 CUDNN_DATA_INT8x4 CUDNN_DATA_UINT8x4 CUDNN_ST…
- CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA
- CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA
- CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA
- CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA
- CUDNN_DATA_INT8x32
- CUDNN_DATA_INT8x4
- CUDNN_DATA_UINT8x4
- CUDNN_STATUS_ALLOC_FAILED
- CUDNN_STATUS_ARCH_MISMATCH
- CUDNN_STATUS_INVALID_VALUE
- CUDNN_STATUS_MAPPING_ERROR
- CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING
- CUDNN_STATUS_VERSION_MISMATCH
- cudnnBackendAttributeName_t:::CUDNN_ATTR_POINTWISE_NAN_PROPAGATION
- cudnnBackendAttributeType_t::CUDNN_TYPE_NAN_PROPOGATION
- CUDNN_TYPE_NAN_PROPOGATION
- CUDNN_ATTR_POINTWISE_NAN_PROPAGATION
- CUDNN_KNOB_TYPE_SPLIT_K
- CUDNN_KNOB_TYPE_USE_TEX
- CUDNN_KNOB_TYPE_KBLOCK
- CUDNN_KNOB_TYPE_LDGA
- CUDNN_KNOB_TYPE_LDGB
- CUDNN_KNOB_TYPE_CHUNK_K
- CUDNN_KNOB_TYPE_SPLIT_H
- CUDNN_KNOB_TYPE_WINO_TILE
- CUDNN_KNOB_TYPE_CTA_SPLIT_K_MODE
- CUDNN_KNOB_TYPE_IDX_MODE
- CUDNN_KNOB_TYPE_SLICED
- CUDNN_KNOB_TYPE_SPLIT_RS
- CUDNN_KNOB_TYPE_SINGLEBUFFER
- CUDNN_KNOB_TYPE_LDGC
- CUDNN_KNOB_TYPE_TILE_CGA
- CUDNN_KNOB_TYPE_NUM_C_PER_BLOCK
- Deprecated Types: cudnnActivationDescriptor_t cudnnActivationMode_t cudnnAttnDescriptor_t cudnnBatchNormMode_t cudnnBatchNormOps_t cudnnConvolutionBwdDataAlgoPerf_t cudnnConvolutionBwdFilterAlgoPerf_t cudnnConvolutionDescriptor_t cudnnConvo…
- cudnnActivationDescriptor_t
- cudnnActivationMode_t
- cudnnAttnDescriptor_t
- cudnnBatchNormMode_t
- cudnnBatchNormOps_t
- cudnnConvolutionBwdDataAlgoPerf_t
- cudnnConvolutionBwdFilterAlgoPerf_t
- cudnnConvolutionDescriptor_t
- cudnnConvolutionFwdAlgoPerf_t
- cudnnFilterDescriptor_t
- cudnnFusedOps_t
- cudnnFusedOpsConstParamLabel_t
- cudnnFusedOpsConstParamPack_t
- cudnnFusedOpsPlan_t
- cudnnFusedOpsPointerPlaceHolder_t
- cudnnFusedOpsVariantParamLabel_t
- cudnnFusedOpsVariantParamPack_t
- cudnnIndicesType_t
- cudnnNanPropagation_t
- cudnnNormAlgo_t
- cudnnNormMode_t
- cudnnNormOps_t
- cudnnOpTensorDescriptor_t
- cudnnPoolingDescriptor_t
- cudnnPoolingMode_t
- cudnnReduceTensorDescriptor_t
- cudnnReduceTensorIndices_t
- cudnnReorderType_t
- cudnnSeqDataDescriptor_t
- cudnnTensorTransformDescriptor_t
- Removed APIs:
| Functions Deprecated in v8, Removed in v9 | Replacement Function |
|---|---|
| cudnnCopyAlgorithmDescriptor() cudnnCreateAlgorithmDescriptor() cudnnCreateAlgorithmPerformance() |  |
| cudnnCreatePersistentRNNPlan() cudnnDestroyPersistentRNNPlan() cudnnSetPersistentRNNPlan() | cudnnBuildRNNDynamic() |
| cudnnDestroyAlgorithmDescriptor() cudnnDestroyAlgorithmPerformance() |  |
| cudnnGetRNNBiasMode() cudnnGetRNNDescriptor_v6() cudnnGetRNNMatrixMathType() cudnnGetRNNPaddingMode() cudnnGetRNNProjectionLayers(… | cudnnGetRNNDescriptor_v8() |
| cudnnFindRNNBackwardDataAlgorithmEx() cudnnFindRNNBackwardWeightsAlgorithmEx() cudnnFindRNNForwardInferenceAlgorithmEx() cudnnFind… |  |
| cudnnGetRNNLinLayerBiasParams() cudnnGetRNNLinLayerMatrixParams() | cudnnGetRNNWeightParams() |
| cudnnGetRNNParamsSize() | cudnnGetRNNWeightSpaceSize() |
| cudnnGetRNNForwardInferenceAlgorithmMaxCount() cudnnGetRNNForwardTrainingAlgorithmMaxCount() |  |
| cudnnGetRNNTrainingReserveSize() cudnnGetRNNWorkspaceSize() | cudnnGetRNNTempSpaceSizes() |
| cudnnRestoreAlgorithm() |  |
| cudnnRNNBackwardData() cudnnRNNBackwardDataEx() | cudnnRNNBackwardData_v8() |
| cudnnRNNBackwardWeights() cudnnRNNBackwardWeightsEx() |  |
| cudnnRNNForwardInference() cudnnRNNForwardInferenceEx() cudnnRNNForwardTraining() cudnnRNNForwardTrainingEx() | cudnnRNNForward() |
| cudnnRNNGetClip() | cudnnRNNGetClip_v9() |
| cudnnRNNSetClip() | cudnnRNNSetClip_v9() |
| cudnnSaveAlgorithm() cudnnSetAlgorithmDescriptor() cudnnSetAlgorithmPerformance() cudnnSetRNNAlgorithmDescriptor() |  |
| cudnnSetRNNBiasMode() cudnnSetRNNDescriptor_v6() cudnnSetRNNMatrixMathType() cudnnSetRNNPaddingMode() cudnnSetRNNProjectionLayers(… | cudnnSetRNNDescriptor_v8() |

- Removed Types: cudnnRNNPaddingMode_t cudnnAttnQueryMap_t
- cudnnRNNPaddingMode_t
- cudnnAttnQueryMap_t
---
上一篇：（首篇）｜索引：[[cuDNN/v9.4.0/API/_index|索引]]｜下一篇：[[cuDNN940-API-Ch02-GraphLibrary]]
