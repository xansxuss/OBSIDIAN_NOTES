---
title: DeepStream 6.4 Extensions Manual - NvDsInterfaceExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsInterfaceExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream介面與資料元件：INvDsElement、IO、Probe、Connection、Action、Signal、PropertyController、設定介面與NvBufSurface/BatchMeta handle。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Interface
---

# DeepStream 6.4 NvDsInterfaceExt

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
| `NvDsBatchMetaHandle` | 單一 NvDsBatchMeta |
| `GstBufferHandle` | 單一 GstBuffer |

方法與使用方式見 [[DS640-GC-08-DS-Components]]、[[DS640-GC-07-Developing-DS-Extensions]]。
