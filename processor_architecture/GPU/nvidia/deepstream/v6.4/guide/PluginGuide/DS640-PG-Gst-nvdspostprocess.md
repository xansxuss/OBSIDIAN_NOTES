---
title: DeepStream 6.4 插件指南 - Gst-nvdspostprocess (Alpha)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdspostprocess.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdspostprocess(Alpha)自訂後處理插件，對nvinfer/nvinferserver輸出的Tensor做自訂解析，多實例對應多路推論。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdspostprocess
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdspostprocess (Alpha)

## 功能概述

`Gst-nvdspostprocess`（6.4 版文件標示為 **Alpha** 階段）是一個**客製化插件**，提供自訂函式庫介面，用於對 [[DS640-PG-Gst-nvinfer]] 或 [[DS640-PG-Gst-nvinferserver]] 輸出的 **Tensor 結果做後處理/解析**（例如將原始張量解析成偵測框、分類標籤或分割遮罩）。

> 若管線中有**多個推論插件**，每個推論插件都需要**對應各自一個 `nvdspostprocess` 實例**來處理其輸出。

## 輸入與輸出

- **輸入**：
  - 輸入 Video Gst Buffer
  - Metadata（`NvDsBatchMeta`）
  - Tensor Meta（`NvDsInferTensorMeta`）——須先在上游 `nvinfer`/`nvinferserver` 設定 `output-tensor-meta=1` 才能取得
- **輸出**：原始 Metadata（`NvDsBatchMeta`），外加解析出的 Object Meta / Classifier Meta（部分版本亦含 Segmentation Meta）

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `gpu-id` | 後處理所用 GPU 裝置（限 dGPU） |
| `config-file-path` / 設定檔 | YAML 格式設定檔路徑，定義 `property`（一般行為設定，如 `labelfile-path`）與 `class-attrs-*`（各類別偵測參數，如 `dbscan-min-score`）等群組 |

## 支援的解析類型（特性）

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 偵測輸出解析 | 含 DBSCAN 分群等後處理 | DS 6.1 |
| SSD (Single Shot Detector) 輸出解析 | | DS 6.1 |

## 典型管線片段

```
uridecodebin uri=file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 ! \
m.sink_0 nvstreammux name=m width=1920 height=1080 batch-size=2 ! \
nvinfer config-file-path=config_infer_primary_post_process.txt ! \
nvdspostprocess config-file-path=config_postprocess.yml ! \
nvdsosd ! nveglglessink
```

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 提供本插件所需的 Tensor Meta 輸出
- [[DS640-PG-Gst-nvdspreprocess]] — 對應的前處理 Alpha 插件
