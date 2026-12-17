---
title: DeepStream 7.1 Extensions Manual - SerializationExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/SerializationExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 序列化擴充：EntityRecorder 錄製訊息到檔案、EntityReplayer 回放、StdComponentSerializer 序列化 Timestamp / Tensor。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Serialization
---

# DeepStream 7.1 SerializationExtension

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.0 同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `bc573c2f-89b3-d4b0-8061-2da8b11fe79a` |
| 版本（7.0 頁面） | 2.5.0 |

## 介面

`nvidia::gxf::ComponentSerializer`（基底 Component，`gxf/serialization/component_serializer.hpp`）—— 序列化元件

## 元件

### EntityRecorder（Codelet）—— 序列化收到的訊息寫檔

| 參數 | 型別 | 說明 |
|------|------|------|
| `receiver` | Handle\<Receiver\> | 要記錄的通道 |
| `entity_serializer` | Handle\<EntitySerializer\> | 序列化器 |
| `directory` | STRING | 輸出目錄 |
| `basename` | STRING（選填） | 檔名（不含副檔名） |
| `flush_on_tick` | BOOL | 每次 tick 刷新緩衝 |

### EntityReplayer（Codelet）—— 從檔案反序列化並發佈

| 參數 | 型別 | 說明 |
|------|------|------|
| `transmitter` | Handle\<Transmitter\> | 回放通道 |
| `entity_serializer` | Handle | 序列化器 |
| `directory` | STRING | 檔案目錄 |
| `batch_size` | UINT64 | 每次 tick 讀取並發佈的 entity 數 |
| `ignore_corrupted_entities` | BOOL | 忽略反序列化失敗的 entity，否則報錯 |

### StdComponentSerializer（ComponentSerializer）

序列化 **Timestamp** 與 **Tensor**；參數 `allocator`（選填，tensor 用）

另有 `StdEntitySerializer`：以多個 component serializer 序列化整個 entity（TCP / 錄放影使用）。

## 用途

- 錄製管線中間資料做離線除錯、回歸測試
- 搭配 [[DS710-EXT-05-NetworkExtension]] 的 TCP 傳輸
