---
title: cuDNN 8.9.7 API Reference Ch02 - Added, Deprecated, and Removed API Functions
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 2 章：Added, Deprecated, and Removed API Functions
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 2 章 Added, Deprecated, and Removed API Functions

> 官方章節：2. Added, Deprecated, and Removed API Functions

- 逐版本（8.0.0 Preview → 8.7.0）列出新增、棄用與移除的 API 函式表。

## 官方內容（節錄）

## 2.1. API Changes for cuDNN 8.7.0

| Backend descriptor types |
|---|
| cudnnRngDistribution_t |
| CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR |
| CUDNN_BACKEND_RNG_DESCRIPTOR |

## 2.2. API Changes for cuDNN 8.5.0

| Backend descriptor types |
|---|
| cudnnBackendNormFwdPhase_t |
| cudnnBackendNormMode_t |
| CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR |
| cudnnFraction_t |
| cudnnSignalMode_t |

## 2.3. API Changes for cuDNN 8.4.0

| Backend descriptor types |
|---|
| cudnnBackendBehaviorNote_t |
| CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR |
| CUDNN_BACKEND_POINTWISE_DESCRIPTOR |
| CUDNN_BACKEND_REDUCTION_DESCRIPTOR |
| cudnnBackendTensorReordering_t |
| cudnnBnFinalizeStatsMode_t |
| cudnnPaddingMode_t |
| cudnnResampleMode_t |

## 2.4. API Changes for cuDNN 8.3.0

| Backend descriptor types |
|---|
| CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR |
| CUDNN_BACKEND_RESAMPLE_DESCRIPTOR |

## 2.5. API Changes for cuDNN 8.2.0

| New functions |
|---|
| cudnnGetActivationDescriptorSwishBeta() |
| cudnnSetActivationDescriptorSwishBeta() |

## 2.6. API Changes for cuDNN 8.1.0

| Backend descriptor types |
|---|
| CUDNN_BACKEND_MATMUL_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR |

## 2.7. API Changes for cuDNN 8.0.3

| Backend descriptor types |
|---|
| CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR |
| CUDNN_BACKEND_ENGINE_DESCRIPTOR |
| CUDNN_BACKEND_ENGINECFG_DESCRIPTOR |
| CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR |
| CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR |
| CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR |
| CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR |
| CUDNN_BACKEND_KNOB_INFO_DESCRIPTOR |
| CUDNN_BACKEND_LAYOUT_INFO_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR |
| CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR |
| CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR |
| CUDNN_BACKEND_TENSOR_DESCRIPTOR |
| CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR |

## 2.8. API Changes for cuDNN 8.0.2

| New functions and data types |
|---|
| cudnnRNNBackwardData_v8() |
| cudnnRNNBackwardWeights_v8() |

## 2.9. API Changes for cuDNN 8.0.0 Preview

| New functions and data types |
|---|
| cudnnAdvInferVersionCheck() |
| cudnnAdvTrainVersionCheck() |
| cudnnBackendAttributeName_t |
| cudnnBackendAttributeType_t |
| cudnnBackendCreateDescriptor() |
| cudnnBackendDescriptor_t |
| cudnnBackendDescriptorType_t |
| cudnnBackendDestroyDescriptor() |
| cudnnBackendExecute() |
| cudnnBackendFinalize() |
| cudnnBackendGetAttribute() |
| cudnnBackendHeurMode_t |
| cudnnBackendInitialize() |
| cudnnBackendKnobType_t |
| cudnnBackendLayoutType_t |
| cudnnBackendNumericalNote_t |
| cudnnBackendSetAttribute() |
| cudnnBuildRNNDynamic() |
| cudnnCTCLoss_v8() |
| cudnnDeriveNormTensorDescriptor() |
| cudnnForwardMode_t |
| cudnnGenStatsMode_t |
| cudnnGetCTCLossDescriptor_v8() |
| cudnnGetCTCLossDescriptorEx() |
| cudnnGetCTCLossWorkspaceSize_v8 |
| cudnnGetFilterSizeInBytes() |
| cudnnGetFoldedConvBackwardDataDescriptors() |
| cudnnGetNormalizationBackwardWorkspaceSize() |
| cudnnGetNormalizationForwardTrainingWorkspaceSize() |
| cudnnGetNormalizationTrainingReserveSpaceSize() |

（表格共 51 列，僅列前 30 列，完整請見 PDF）

For our deprecation policy, refer to the Backward Compatibility And Deprecation Policy.

| Deprecated functions and data types | Replaced with |
|---|---|
| cudnnCopyAlgorithmDescriptor() |  |
| cudnnCreateAlgorithmDescriptor() |  |
| cudnnCreatePersistentRNNPlan() | cudnnBuildRNNDynamic() |
| cudnnDestroyAlgorithmDescriptor() |  |
| cudnnDestroyPersistentRNNPlan() |  |
| cudnnFindRNNBackwardDataAlgorithmEx() |  |
| cudnnFindRNNBackwardWeightsAlgorithmEx() |  |
| cudnnFindRNNForwardInferenceAlgorithmEx() |  |
| cudnnFindRNNForwardTrainingAlgorithmEx() |  |
| cudnnGetAlgorithmDescriptor() |  |
| cudnnGetAlgorithmPerformance() |  |
| cudnnGetAlgorithmSpaceSize() |  |
| cudnnGetRNNBackwardDataAlgorithmMaxCount() |  |
| cudnnGetRNNBackwardWeightsAlgorithmMaxCount() |  |
| cudnnGetRNNDescriptor_v6() cudnnGetRNNMatrixMathType() cudnnGetRNNBiasMode() cudnnGetRNNPaddingMode() cudnnGetRNNProjectionLayers(… | cudnnGetRNNDescriptor_v8() |
| cudnnGetRNNForwardInferenceAlgorithmMaxCount() |  |
| cudnnGetRNNForwardTrainingAlgorithmMaxCount() |  |
| cudnnGetRNNLinLayerBiasParams() cudnnGetRNNLinLayerMatrixParams() | cudnnGetRNNWeightParams() |
| cudnnGetRNNParamsSize() | cudnnGetRNNWeightSpaceSize() |
| cudnnGetRNNWorkspaceSize() cudnnGetRNNTrainingReserveSize() | cudnnGetRNNTempSpaceSizes() |
| cudnnPersistentRNNPlan_t |  |
| cudnnRestoreAlgorithm() |  |
| cudnnRNNBackwardData() cudnnRNNBackwardDataEx() | cudnnRNNBackwardData_v8() |
| cudnnRNNBackwardWeights() cudnnRNNBackwardWeightsEx() | cudnnRNNBackwardWeights_v8() |
| cudnnRNNForwardInference() cudnnRNNForwardInferenceEx() cudnnRNNForwardTraining() cudnnRNNForwardTrainingEx() | cudnnRNNForward() |
| cudnnRNNGetClip() | cudnnRNNGetClip_v8() |
| cudnnRNNSetClip() | cudnnRNNSetClip_v8() |
| cudnnSaveAlgorithm() |  |
| cudnnSetAlgorithmDescriptor() |  |
| cudnnSetAlgorithmPerformance() |  |

（表格共 33 列，僅列前 30 列，完整請見 PDF）

| Removed functions and data types |
|---|
| cudnnConvolutionBwdDataPreference_t |
| cudnnConvolutionBwdFilterPreference_t |
| cudnnConvolutionFwdPreference_t |
| cudnnGetConvolutionBackwardDataAlgorithm() |
| cudnnGetConvolutionBackwardFilterAlgorithm() |
| cudnnGetConvolutionForwardAlgorithm() |
| cudnnGetRNNDescriptor() |
| cudnnSetRNNDescriptor() |


---
上一章：[[cuDNN897-API-Ch01-Introduction]]｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch03-OpsInfer]]
