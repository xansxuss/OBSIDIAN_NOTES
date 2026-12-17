---
title: DeepStream 6.4 插件指南 - Gst-nvinferserver
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvinferserver.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvinferserver以Triton Inference Server執行推論的插件，與nvinfer的差異、設定檔格式(prototxt)、串接推論支援。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvinferserver
  - Triton
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvinferserver

## 與 Gst-nvinfer 的核心差異

`Gst-nvinferserver` 功能定位與 [[DS640-PG-Gst-nvinfer]] 相同（對輸入資料執行推論），差別在於**推論引擎換成 NVIDIA Triton Inference Server**（前身為 TensorRT Inference Server），而非直接呼叫 TensorRT。這讓使用者能運用 Triton 的多框架支援（TensorFlow、PyTorch、ONNX Runtime、TensorRT 引擎皆可）、模型倉儲（model repository）管理、以及透過 gRPC/C-API 連線到**遠端**或本機 Triton 伺服器的能力。

## 輸入與輸出

- **輸入**：批次化的 NV12/RGBA Gst Buffer + 已附加 `NvDsBatchMeta`；模型倉儲路徑（`model_repo.root`）+ 倉儲內該模型的 `config.pbtxt`
- **輸出**：與 nvinfer 相同，依網路類型附加 `NvDsObjectMeta`、`NvDsClassifierMeta`、`NvDsInferSegmentationMeta`、`NvDsInferTensorMeta` 其中一種或多種

## 設定檔格式

**採用 `prototxt`（Protocol Buffers 文字格式）**，而非 nvinfer 的 Key File 格式——這是兩者設定檔最直觀的差異，撰寫設定檔時需特別留意語法不同。控制參數同樣可透過 `config-file-path` 屬性指定設定檔，部分參數也可透過 GObject 屬性直接設定並覆蓋設定檔內容，例如 batch size、process mode。

## 進階特性

- **Triton ensemble 模式**：允許在 Triton 的自訂後端（custom backend）中完成前處理或後處理，而非都在 DeepStream 端處理
- **串接式推論（cascaded inferencing）**：與 nvinfer 相同，可串接多個 nvinferserver 實例（或與 nvinfer 混用）做偵測+分類的管線
- **`input_tensor_from_meta`**：可接收由 `Gst-nvdspreprocess` 插件附加的 `GstNvDsPreProcessBatchMeta`，啟用後 nvinferserver 內部會跳過自己的前處理，直接使用前處理插件準備好的張量

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 對應的 TensorRT 原生推論插件
- [[DS640-PG-Gst-nvdspreprocess]] — 前處理插件，可透過 `input_tensor_from_meta` 與本插件搭配
- [[DS640-PG-01-MetaData]] — 共用的 metadata 輸出結構
