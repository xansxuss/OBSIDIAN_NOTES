---
title: "DeepStream 8.0 SerializationExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/SerializationExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 序列化 extension：EntityRecorder/EntityReplayer 與 StdComponentSerializer，用於離線錄製與重播
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GXF
  - NVIDIA
---

用於序列化訊息的 extension。

## 介面

`nvidia::gxf::ComponentSerializer`：序列化元件的介面。

## 元件

### EntityRecorder

序列化收到的訊息並寫入檔案（Codelet）。

| 參數 | 說明 | 型別 |
|---|---|---|
| `receiver` | 要記錄的 receiver 通道 | HANDLE（Receiver） |
| `entity_serializer` | entity 序列化器 | HANDLE（`EntitySerializer`） |
| `directory` | 儲存檔案的目錄 | STRING |
| `basename` | 使用者指定的檔名（不含副檔名，選用） | STRING |
| `flush_on_tick` | 為 true 時每次 tick 都沖刷輸出緩衝 | BOOL |

### EntityReplayer

從檔案反序列化並發布訊息（Codelet）。

| 參數 | 說明 | 型別 |
|---|---|---|
| `transmitter` | 重播 entity 的 transmitter 通道 | HANDLE |
| `entity_serializer` | entity 序列化器 | HANDLE |
| `directory` | 檔案所在目錄 | STRING |
| `batch_size` | 每次 tick 讀取並發布的 entity 數 | UINT64 |
| `ignore_corrupted_entities` | 預設忽略無法反序列化的 entity；否則產生失敗 | BOOL |

### StdComponentSerializer

序列化 Timestamp 與 Tensor 元件（基底 `ComponentSerializer`）。

| 參數 | 說明 |
|---|---|
| `allocator` | tensor 元件用的記憶體配置器（選用） |

錄製／重播可用於離線重現問題與測試。

相關：[[DS800-EXT-06-Network]]（Entity 序列化器的使用）、[[DS800-EXT-13-UCX]]。
