---
title: DeepStream 6.4 插件指南 - Gst-nvinfer
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvinfer.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvinfer推論插件：TensorRT推論、Primary/Secondary模式、設定檔規格、支援的網路類型與特性演進表。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvinfer
  - TensorRT
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvinfer

## 功能概述

`Gst-nvinfer` 是 DeepStream 管線中負責**以 TensorRT 執行推論**的核心插件。它先依網路需求對輸入畫面做格式轉換與縮放等轉換處理，再把轉換後的資料交給底層函式庫執行推論。TensorRT 介面細節可參考官方 TensorRT Developer Guide；插件支援 TensorRT 的 `IPlugin` 介面以實作自訂層（custom layer）。

## 運作模式

- **Primary 模式**：對整張畫面（full frame）執行推論，通常是物件偵測。
- **Secondary 模式**：對上游元件已加入 metadata 的**個別物件**執行推論（例如對偵測出的車輛再做車型分類），可用於**串接式推論（cascaded inferencing）**——多個 nvinfer 實例依序串起，一個做偵測、後面接數個做分類。

支援的網路類型：多類別物件偵測、多標籤分類、語意分割（semantic segmentation）、實例分割（instance segmentation）。

## 輸入與輸出

- **輸入**：Gst Buffer（批次化的 NV12/RGBA）+ 已附加 `NvDsBatchMeta`（`NvDsFrameMeta`）；模型來源可為 Caffe Model/Prototxt、ONNX、UFF、TAO 加密模型（key）、或直接提供先前由模型轉換器產生的 TensorRT engine 檔
- **輸出**：依網路類型與設定，附加 `NvDsObjectMeta`、`NvDsClassifierMeta`、`NvDsInferSegmentationMeta`、`NvDsInferTensorMeta`（原始推論張量輸出）其中一種或多種

## 控制參數

控制參數主要來自**設定檔**（透過 `config-file-path` 屬性指定，採 Key File 格式），另可透過 GObject 屬性直接設定（**會覆蓋設定檔中的對應參數**），常見屬性包含：batch-size（批次大小）、inference-interval（推論間隔，非每幀都推論以節省算力）、是否附加原始推論張量輸出作為 buffer metadata、是否附加實例分割遮罩至物件 metadata 等。

## Gst-nvinfer File Configuration Specifications（設定檔重點）

設定檔採 freedesktop Key File 格式，`[property]` 群組設定插件的一般行為（**必要**群組），常見鍵值（對照 `gstnvinfer_property_parser.h` 原始碼）：

| 鍵值 | 說明 |
|---|---|
| `network-mode` | 推論精度模式（FP32/FP16/INT8） |
| `model-engine-file` | 預先建置好的 TensorRT engine 檔路徑 |
| `int8-calib-file` | INT8 量化校正快取檔 |
| `workspace-size` | TensorRT 建置 engine 時的 workspace 大小限制 |
| `net-scale-factor` / `offsets` / `mean-file` | 輸入影像正規化參數（縮放係數、各通道偏移值、或整張 mean 影像檔） |
| `model-color-format` | 模型期望的輸入色彩格式 |
| `maintain-aspect-ratio` | 縮放時是否保持長寬比（letterbox） |
| `symmetric-padding` | 保持長寬比時是否對稱補邊 |
| `batch-size` | 批次大小 |
| `output-blob-names` | 指定輸出層名稱（多輸出網路時需要） |
| `op-tensor-files` / `raw-output-file-write` | 除錯用：將原始輸出張量寫出至檔案 |

另有 `[class-attrs-…]` 群組可針對各別類別設定獨立的信心閾值等參數。

## 特性演進重點（依版本累積，6.4 當時已支援）

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| Explicit Full Dimension Network Support | 支援 TensorRT 動態形狀（dynamic shapes）網路 | DS 5.0 |
| Non-maximum Suppression (NMS) | 新的 bounding box 群聚演算法 | DS 5.0 |
| Instance Segmentation (MaskRCNN) | 實例分割，含輸出解析器並附加遮罩至物件 metadata | DS 5.0 |
| ROI 模式下的多批次推論 | 配合 `gst-nvdspreprocess` 設定的多個 ROI，batch-size 需等於 ROI 總數 | DS 6.0 |
| Bounding Box 裁切至 ROI 邊界 | | DS 6.2 |

> 註：6.4 版的 `Gst-nvinfer` 文件內容與 7.1/8.0 等後續版本大致延續同一套設計（Primary/Secondary 模式、設定檔格式皆相同），後續版本（如 DS 9.0 支援旋轉框 OBB）屬於更新功能，6.4 當時尚未支援。

## 相關筆記

- [[DS640-PG-01-MetaData]] — nvinfer 輸出所填入的 metadata 結構
- [[DS640-PG-Gst-nvinferserver]] — 以 Triton 取代 TensorRT 原生推論的對應插件
- [[DS640-PG-Gst-nvdspreprocess]] — ROI 模式下與 nvinfer 搭配使用的前處理插件
- [[DS640-PG-Gst-nvtracker]] — nvinfer 之後接續的追蹤插件
- [[project-556-ai-alert]] — 使用者YOLOv8多路推論告警專案，若改用DeepStream，nvinfer設定檔規格是導入自訂模型的關鍵
