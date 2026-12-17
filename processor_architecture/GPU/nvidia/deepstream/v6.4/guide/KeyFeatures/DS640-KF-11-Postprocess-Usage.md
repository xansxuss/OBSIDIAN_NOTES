---
title: DeepStream 6.4 官方文件 - Gst-nvdspostprocess in DeepStream (使用教學)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_postprocessing_plugin.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 示範如何停用nvinfer/nvinferserver內建後處理、改用Gst-nvdspostprocess自訂解析分類器/偵測器張量輸出的實作教學。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - nvdspostprocess
  - nvidia
---

# DeepStream 6.4 官方文件 - Gst-nvdspostprocess in DeepStream（使用教學）

## 概述

本頁為 [[DS640-PG-Gst-nvdspostprocess]] 插件（DS 6.1 發布，Alpha階段）的**實作教學**，示範如何將原本在 [[DS640-PG-Gst-nvinfer]] 或 `Gst-nvinferserver` 內建的**後處理（post-processing）**關閉，改由 `Gst-nvdspostprocess` 以**自訂函式庫**進行張量解析，方便使用者客製化偵測/分類結果的解析邏輯。

## 停用內建後處理的設定方式

### nvinfer（TensorRT 路徑）

於 `nvinfer` 設定檔中設定：
```ini
network-type=100       ; 停用nvinfer內建後處理
output-tensor-meta=1   ; 將張量輸出附加到輸入buffer的metadata
```

### nvinferserver（Triton 路徑）

於設定檔（protobuf 格式）中設定：
```protobuf
infer_config {
  postprocess {
    other {}          # 清空postprocess內容 = 停用原生後處理
  }
}
output_control {
  output_tensor_meta: true   # 啟用張量輸出metadata附加
}
```

## 對應的 nvdspostprocess 設定檔（YAML）

以分類器（classifier）為例，建立對應的 `config_classifier.yml`：
```yaml
property:
  gpu-id: 0
  network-type: 1   # 1=分類器(classifier)，依網路型別調整
  process-mode: 1   # 1=Full Frame(Primary)，2=Secondary(On Object)
  gie-unique-id: 1  # 對應nvinfer/nvinferserver設定中的unique_id
```

常用屬性：

| 屬性 | 說明 |
|---|---|
| `process-mode` | `1`=全畫面（Primary）、`2`=針對物件（Secondary） |
| `gie-unique-id` | 指定要解析哪個GIE（unique_id）的張量輸出 |
| `network-type` | 指定網路類別（偵測器/分類器等） |

> 偵測器（如 YOLOv3、Faster R-CNN）亦可套用相同流程：關閉 `nvinfer` 的內建解析，改交由 `Gst-nvdspostprocess` 的 `postprocesslib_impl`（或自訂函式庫）處理 bounding box 解析。

## 使用情境

- 需要**客製化**偵測框解析邏輯（如非標準輸出格式的模型）
- 需要將**多個推論插件**的輸出各自以獨立的後處理實例分開處理（多 GIE 管線中，每個 `nvinfer` 須對應一個 `nvdspostprocess` 實例）
- 替換官方預設 `postprocesslib_impl` 為自行開發的 `.so` 函式庫（設定 `postprocesslib-name` / `postprocesslib-config-file`）

## 相關筆記

- [[DS640-PG-Gst-nvdspostprocess]] — 本教學所使用的插件本身屬性與功能總覽
- [[DS640-PG-Gst-nvinfer]] — 搭配使用、需停用內建後處理的推論插件
