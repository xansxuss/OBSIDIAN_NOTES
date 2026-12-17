---
title: "DeepStream 8.0 Plugin Guide — Gst-nvinferserver"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvinferserver.html
author:
published:
created: 2026-11-20
description: Gst-nvinferserver Triton Inference Server 推論插件的功能、設定檔格式與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - Triton
  - nvinferserver
  - 推論
---

## 功能概述

Gst-nvinferserver 使用 NVIDIA Triton Inference Server 對影像進行推論，支援多種後端框架。

- 上游提供批次化 NV12 / RGBA buffer，底層透過 `libnvds_infer_server` 完成前處理並送往 Triton
- **前處理公式**：`y = netscalefactor × (x − mean)`，輸出格式支援 float / half / int8 / uint8 / int16 / uint16 / int32 / uint32
- 支援的網路類型：多類別物件偵測、多標籤分類、語意分割

### 支援後端框架

| 平台 | 支援框架 |
|------|---------|
| dGPU x86 | TensorRT、TensorFlow（GraphDef / SavedModel）、ONNX、PyTorch |
| Jetson | TensorRT、TensorFlow |

> TensorFlow 與 ONNX 可搭配 TensorRT 加速（Framework-Specific Optimization）

---

## 輸入與輸出

| 類別 | 內容 |
|------|------|
| 輸入 | Gst Buffer、已附加 NvDsFrameMeta 的 NvDsBatchMeta、模型倉庫路徑（model_repo.root）、gRPC 端點（grpc.url）、含 config.pbtxt 的模型目錄 |
| 輸出 | 原始 Gst Buffer + 推論 metadata（NvDsObjectMeta / NvDsClassifierMeta / NvDsInferSegmentationMeta / NvDsInferTensorMeta） |

> 同一程序內所有插件實例必須共用相同的模型根目錄。

---

## 推論模式

| 模式 | 說明 |
|------|------|
| **Primary** | 對完整影格進行推論 |
| **Secondary** | 對上游已加入 metadata 的物件推論；搭配 tracker 且啟用 async_mode 時，快取相同物件 ID 的分類結果，僅首次出現或面積增加 20% 以上時重新推論 |
| **Preprocessed Tensor Input** | 略過內部前處理，直接讀取上游 Gst-nvdspreprocess 附加的 `GstNvDsPreProcessBatchMeta` 張量（需設定 `input_tensor_from_meta`） |

---

## 設定檔格式（prototxt）

採用 Protocol Buffers prototxt 格式，定義於 `nvdsinferserver_plugin.proto` 與 `nvdsinferserver_config.proto`。

### 主要區塊

| 區塊 | 用途 |
|------|------|
| `PluginControl` | 設定檔入口，包含 infer_config、input_control、output_control |
| `InferenceConfig` | 底層推論設定：unique_id、gpu_ids、max_batch_size、backend、preprocess 等 |
| `BackendParams` | 輸入輸出層、Triton 參數（model_name、model_repo、grpc）、記憶體類型 |
| `PreProcessParams` | network_format（RGB / BGR / GRAY）、tensor_order、縮放方式、normalize（scale_factor、channel_offsets、mean_file） |
| `PostProcessParams` | labelfile_path + 後處理類型（detection / classification / segmentation / other / triton_classification，擇一） |
| `InputControl / OutputControl` | 輸入模式、物件過濾、偵測結果過濾、是否附加 tensor metadata |

---

## 主要 Gst Properties

> GObject 屬性的值會覆蓋設定檔中的同名參數。

| 屬性 | 說明 |
|------|------|
| `config-file-path` | 設定檔絕對路徑 |
| `process-mode` | 0 無 / 1 完整影格 / 2 物件裁切 |
| `unique-id` | 此 GIE 產生 metadata 的唯一 ID |
| `infer-on-gie-id` | 次推論時操作的上游 GIE ID |
| `operate-on-class-ids` | 操作的類別 ID（冒號分隔） |
| `batch-size` | 單批次推論的影格或物件數量 |
| `interval` | 每次推論間隔跳過的批次數 |

---

## 進階功能

- **Triton Ensemble 模式**：前後處理可接自訂 backend，形成完整推論鏈
- **gRPC 模式**：Triton 以獨立程序執行，插件透過 gRPC 通訊
- **CUDA buffer 共享**（x86 dGPU）：減少記憶體拷貝提升效能
- **自訂解析函式**：透過 `custom_lib` 實作自訂後處理邏輯

---

## 與 Gst-nvinfer 的比較

| 項目 | Gst-nvinfer | Gst-nvinferserver |
|------|------------|-------------------|
| 後端 | TensorRT | Triton（多框架） |
| 設定格式 | Key File | prototxt |
| 效能 | 基準 | 比 nvinfer 慢 5–15% |
| ARM SBSA gRPC | — | 比 x86 慢 |
| 適用場景 | 單一 TRT 模型、低延遲 | 多框架、模型管理、gRPC 部署 |

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — TensorRT 推論插件
- [[DS800-PG-Gst-nvtracker]] — 物件追蹤插件
