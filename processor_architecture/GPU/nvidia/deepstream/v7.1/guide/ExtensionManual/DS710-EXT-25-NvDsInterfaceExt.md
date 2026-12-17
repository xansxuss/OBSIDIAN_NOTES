---
title: DeepStream 7.1 Extensions Manual - NvDsInterfaceExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsInterfaceExt.html
author: NVIDIA
published:
created: 2026-11-28
description: DeepStream 介面與資料元件：INvDsElement、IO、Probe、Connection、Action、Signal、PropertyController、設定介面與 NvBufSurface / BatchMeta handle。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Interface
---

# DeepStream 7.1 NvDsInterfaceExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `f787f50d-9004-4e85-88b9-1ed1894257f2` |
| 版本 | 1.6.0 |
| 標頭 | `nvdsinterface/interfaces.hpp` |

## 介面

| 介面 | 基底 | 說明 |
|------|------|------|
| `INvDsElement` | Component | GStreamer element 型元件 |
| `INvDsIO` | Component | INvDsElement 的 I/O |
| `INvDsInput` / `INvDsOutput` | INvDsIO | 輸入 / 輸出 |
| `INvDsProbe` | Component | 監看 / 操作 I/O 資料 |
| `INvDsConnection` | Component | 元素間連線 |
| `INvDsComponent` | Component | 自訂 DeepStream 元件 |
| `INvDsInPlaceDataHandler` | INvDsComponent | 處理 probe callback |
| `INvDsAction` | Component | 觸發元素動作 |
| `INvDsSignal` | Component | 元素事件 callback |
| `INvDsPropertyController` | Component | 元素屬性控制 |
| `INvDsAudioTemplatePluginConfigComponent` / `INvDsVideoTemplatePluginConfigComponent` | Component | template 插件設定 |
| `INvDsInferModelConfigComponent` | Component | nvinfer 模型設定 |
| `INvDsGxfDataTranslator` | Component | DS ↔ GXF 資料轉譯 |

## 資料元件

| 元件 | 持有 |
|------|------|
| `NvBufSurfaceHandle` | 單一 NvBufSurface |
| `NvBufAudioHandle` | 單一 NvBufAudio |
| `NvDsBatchMetaHandle` | 單一 NvDsBatchMeta |
| `GstBufferHandle` | 單一 GstBuffer |

方法與使用方式見 [[DS710-GC-08-DS-Components]]、[[DS710-GC-07-Developing-DS-Extensions]]。
