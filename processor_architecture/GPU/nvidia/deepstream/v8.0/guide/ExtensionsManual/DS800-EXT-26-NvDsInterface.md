---
title: "DeepStream 8.0 NvDsInterfaceExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsInterfaceExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 介面定義（INvDsElement/IO/Connection/Component/Probe/Action/Signal 等）與資料元件 handle
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Interface
  - NVIDIA
---

DeepStream 的介面與資料元件。

## 介面

| 介面 | 基底 | 說明 |
|---|---|---|
| `INvDsElement` | Component | 以 GStreamer element 為基礎的元件介面 |
| `INvDsIO` | Component | `INvDsElement` 的 I/O 介面 |
| `INvDsInput` / `INvDsOutput` | `INvDsIO` | 輸入／輸出 I/O 介面 |
| `INvDsProbe` | Component | probe 介面，監看並操作流經 I/O 的資料 |
| `INvDsConnection` | Component | 表示 `INvDsElement` 元件之間的連接 |
| `INvDsComponent` | Component | 實作自訂 DeepStream 領域元件的介面 |
| `INvDsInPlaceDataHandler` | `INvDsComponent` | 處理 probe 回呼的元件介面 |
| `INvDsAction` | Component | 動作元件介面；action 是送給元素、觸發對應行為的觸發器 |
| `INvDsSignal` | Component | 訊號元件介面；signal 是事件發生時元素發出的回呼 |
| `INvDsPropertyController` | Component | 從 `INvDsElement` 元件實作屬性控制器的介面 |
| `INvDsAudioTemplatePluginConfigComponent` | Component | 描述音訊 template 外掛元件設定的基底型別 |
| `INvDsVideoTemplatePluginConfigComponent` | Component | 描述視訊 template 外掛元件設定的基底型別 |
| `INvDsInferModelConfigComponent` | Component | 描述 `nvinfer` 模型設定的基底型別 |
| `INvDsGxfDataTranslator` | Component | 在 DeepStream 與 GXF 資料結構之間轉換的元件基底型別 |

## 資料元件

| 元件 | 持有 |
|---|---|
| `NvBufSurfaceHandle` | 單一 `NvBufSurface` 實例 |
| `NvBufAudioHandle` | 單一 `NvBufAudio` 實例 |
| `NvDsBatchMetaHandle` | 單一 `NvDsBatchMeta` 實例 |
| `GstBufferHandle` | 單一 `GstBuffer` 實例 |

使用這些介面的具體元件見 [[DS800-EXT-20-NvDsBase]]、[[DS800-GC-08-DS-Components]]。
