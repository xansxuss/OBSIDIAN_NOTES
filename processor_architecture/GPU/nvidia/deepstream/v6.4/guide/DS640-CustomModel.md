---
title: DeepStream 6.4 官方文件 - Using a Custom Model with DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_using_custom_model.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: nvinfer自訂模型整合機制：自訂bbox parser、IPlugin自訂TensorRT層、多輸入層初始化、自訂CUDA引擎建立介面。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - CustomModel
  - TensorRT
  - nvidia
---

# DeepStream 6.4 官方文件 - Using a Custom Model with DeepStream

## 概述

DeepStream SDK 可被客製化以支援**自訂類神經網路**做物件偵測與分類，核心機制皆圍繞 [[DS640-PG-Gst-nvinfer]] 插件的擴充介面展開。

## 必要設定參數（`[property]` 群組）

於 `nvinfer` 設定檔（如 `config_infer_primary.txt`）的 `[property]` 群組須指定：

| 參數 | 說明 |
|---|---|
| `model-file` / `proto-file` | Caffe 模型檔與prototxt（舊版，Caffe/UFF支援已逐步移除） |
| `onnx-file` | ONNX 模型檔（目前主流格式） |
| `model-engine-file` | 若已產生TensorRT引擎檔可直接指定 |
| `int8-calib-file` | INT8模式所需校正檔 |
| `network-type` | 網路類型（偵測器/分類器/分割器等） |
| `model-color-format` | 模型輸入色彩格式 |
| `process-mode` | 主要(Primary)/次要(Secondary)推論模式 |
| `infer-dims` | 輸入張量維度 |

## 自訂模型實作介面

`nvinfer` 提供以下擴充介面：

### 1. 自訂 Bounding Box 解析（Custom Output Parsing）

針對自訂偵測器/分類器的輸出格式撰寫解析函式，透過設定檔的 `parse-bbox-func-name`（偵測器）或 `parse-classifier-func-name`（分類器）指定函式名稱，並以 `custom-lib-path` 指向編譯好的函式庫 `.so`。範例程式與 Makefile 位於：
```
sources/libs/nvdsinfer_customparser/
```

目前內建支援的輸出解析類型含：**FasterRCNN、MaskRCNN、SSD、YoloV3/V3Tiny/V2/V2Tiny、DetectNet**。

### 2. IPlugin 介面（支援 TensorRT 未原生支援的層）

DeepStream 支援透過 **IPlugin** 介面實作 TensorRT 不原生支援的網路層。官方範例 `objectDetector_SSD`、`objectDetector_FasterRCNN`、`objectDetector_YoloV3` 皆展示了 IPlugin 的具體實作方式。

### 3. 多輸入層初始化

針對網路具有**多個輸入層**（非僅影像輸入）的情況，提供介面可初始化**非影像類**輸入層。

### 4. 自訂 CUDA 引擎建立

除了標準的模型解析 API，亦可改用 **TensorRT Layer API** 直接以程式方式建構 CUDA 引擎，取代一般的模型解析流程（適合官方 parser 不支援的特殊網路架構）。

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 本頁所有自訂機制皆圍繞此插件的擴充點
- [[DS640-Tutorial-YOLO]] — 自訂Bounding Box解析介面的實際應用範例（YOLO bbox parser）
