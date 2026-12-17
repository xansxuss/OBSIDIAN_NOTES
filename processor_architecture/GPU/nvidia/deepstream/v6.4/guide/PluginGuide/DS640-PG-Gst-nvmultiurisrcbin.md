---
title: DeepStream 6.4 插件指南 - Gst-nvmultiurisrcbin (Alpha)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvmultiurisrcbin.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvmultiurisrcbin(Alpha)整合nvds_rest_server+nvurisrcbin+nvstreammux的多路來源管理bin，REST API動態增減來源。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvmultiurisrcbin
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvmultiurisrcbin (Alpha)

## 功能概述

`Gst-nvmultiurisrcbin`（6.4 版文件標示為 **Alpha** 階段）將三個主要 DeepStream 元件整合進**單一 GstBin**：

- **`nvds_rest_server`**：提供 REST API，可在**執行期動態新增/移除來源**、查詢串流狀態等
- **[[DS640-PG-Gst-nvurisrcbin]]**：每個輸入來源各自一個實例
- **[[DS640-PG-Gst-nvstreammux]]**（或新版）：將多個 `nvurisrcbin` 輸出批次化

讓開發者不需手動管理多個 `nvurisrcbin` 實例與對應的 streammux pad，就能建構**可動態增減來源**的多路分析管線。官方範例 `deepstream-test5-app` 展示了搭配 [[DS640-PG-Gst-nvmsgconv]]、[[DS640-PG-Gst-nvmsgbroker]] 的完整使用方式。

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `uri-list` | 逗號分隔的多個來源 URI 清單 |
| （其餘屬性） | 大致對應 `nvurisrcbin` 的各項屬性，套用於 bin 內所有來源實例 |

## REST API 功能演進（部分節錄）

| 功能 | 說明 | 首次支援版本 |
|---|---|---|
| `nvdsosd` 「process-mode」屬性更新 | 透過 REST API 動態更新 OSD 繪製模式 | DS 6.4 |
| 應用程式層級退出 | 透過 API 要求應用程式結束 | DS 6.4 |
| GET 查詢串流資訊 | | DS 7.0（6.4 之後） |

## 相關筆記

- [[DS640-PG-Gst-nvurisrcbin]] — 本 bin 內部管理的單一來源元件
- [[DS640-PG-Gst-nvstreammux]] — 本 bin 內部整合的批次化元件
- [[multi-stream-inference]] — 使用者的多路推論架構(multiprocessing)，本插件的REST API動態增減來源概念可供對照參考
