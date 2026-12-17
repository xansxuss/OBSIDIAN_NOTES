---
title: "DeepStream 8.0 NvDs3dProcessingExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDs3dProcessingExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 3D 資料擷取、處理與渲染 extension：NvDs3dSrc/Sink/Filter 與深度/色彩/點雲資訊紀錄器
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - 3D
  - NVIDIA
---

用於 3D 資料擷取、處理與渲染的 DeepStream extension。

## 元件

| 元件 | 基底 | 說明 | 參數 |
|---|---|---|---|
| `NvDs3dSrc` | `INvDsElement` | 以自訂函式庫載入 3D 資料，作為 source | `config-file`（自訂 3D 資料載入器設定檔）、`out`（`NvDsStaticOutput`，格式 ANY，選用） |
| `NvDs3dSink` | `INvDsElement` | 以自訂函式庫渲染 3D 資料，作為 sink | `config-file`（自訂渲染器設定檔）、`in`（`NvDsStaticInput`，格式 ANY，選用） |
| `NvDs3dFilter` | `INvDsElement` | 以自訂函式庫載入並處理 3D 資料（見 gst-nvds3d 外掛） | `config-file`（選用）、`in`、`out`（皆 ANY，選用） |
| `NvDs3dDataDepthInfoLogger` | `INvDsInPlaceDataHandler` | 記錄流經管線的 3D 資料深度資訊 | `dump-file-path`、`probe-connector`（`NvDsProbeConnector`，皆選用） |
| `NvDs3dDataColorInfoLogger` | 同上 | 記錄色彩資訊 | 同上 |
| `NvDs3dDataPointCloudInfoLogger` | 同上 | 記錄點雲資訊 | 同上 |

NvDs 元件的 `in`／`out` 都是 `NvDsStaticInput`／`NvDsStaticOutput` handle，用於連接元件。

相關：[[DS800-EXT-20-NvDsBase]]（I/O 基本元件）。
