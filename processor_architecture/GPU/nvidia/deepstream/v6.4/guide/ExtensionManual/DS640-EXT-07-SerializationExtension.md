---
title: DeepStream 6.4 Extensions Manual - SerializationExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/SerializationExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF序列化擴充：EntityRecorder錄製訊息到檔案、EntityReplayer回放、StdComponentSerializer序列化Timestamp/Tensor。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Serialization
---

# DeepStream 6.4 SerializationExtension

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
- 搭配 [[DS640-EXT-05-NetworkExtension]] 的 TCP 傳輸
