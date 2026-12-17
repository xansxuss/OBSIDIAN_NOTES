---
title: cuDNN 8.9.7 API Reference Ch01 - Introduction
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 API Reference 第 1 章：Introduction
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/API
tags:
  - cuDNN
  - api
  - nvidia
  - GPU
---

# 第 1 章 Introduction

> 官方章節：1. Introduction

- cuDNN 8 把原本單一函式庫拆成 6 個子函式庫（皆動態載入，另有 `cudnn` shim 層依需求開啟正確的函式庫）：
  - `cudnn_ops_infer`：handle／descriptor／tensor 工具與常見推論運算
  - `cudnn_ops_train`：BatchNorm、softmax、dropout 等訓練運算（依賴 ops_infer）
  - `cudnn_cnn_infer` / `cudnn_cnn_train`：卷積網路的推論／訓練
  - `cudnn_adv_infer` / `cudnn_adv_train`：RNN、CTC loss、multi-head attention
  - `cudnnBackend*`：8.x 新增的 backend 描述符與屬性（Graph API 的底層）

## 官方內容（節錄）
- **`cudnn_ops_infer`**：This entity contains the routines related to cuDNN context creation and destruction, tensor descriptor management, tensor utility routines, and the inference portion of common machine learning algorithms such as batch normalization, softmax, dropout, and so on…
- **`cudnn_ops_train`**：This entity contains common training routines and algorithms, such as batch normalization, softmax, dropout, and so on. The cudnn_ops_train library depends on cudnn_ops_infer.
- **`cudnn_cnn_infer`**：This entity contains all routines related to convolutional neural networks needed at inference time. The cudnn_cnn_infer library depends on cudnn_ops_infer.
- **`cudnn_cnn_train`**：This entity contains all routines related to convolutional neural networks needed during training time. The cudnn_cnn_train library depends on cudnn_ops_infer, cudnn_ops_train, and cudnn_cnn_infer.
- **`cudnn_adv_infer`**：This entity contains all other features and algorithms. This includes RNNs, CTC loss, and multi-head attention. The cudnn_adv_infer library depends on cudnn_ops_infer.
- **`cudnn_adv_train`**：This entity contains all the training counterparts of cudnn_adv_infer. The cudnn_adv_train library depends on cudnn_ops_infer, cudnn_ops_train, and cudnn_adv_infer.
- **`cudnnBackend*`**：Introduced in cuDNN version 8.x, this entity contains a list of valid cuDNN backend descriptor types, a list of valid attributes, a subset of valid attribute values, and a full description of each backend descriptor type and their attributes.
- **`cudnn`**：This is an optional shim layer between the application layer and the cuDNN code. This layer opportunistically opens the correct library for the API at runtime.

---
上一章：（首章）｜索引：[[cuDNN/v8.9.7/API/_index|索引]]｜下一章：[[cuDNN897-API-Ch02-APIChanges]]
