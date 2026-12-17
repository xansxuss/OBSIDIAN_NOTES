---
title: "DeepStream 8.0 NvDsUcxExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsUcxExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 以 UCX 傳送／接收資料的 Client/Server Sink 與 Src 元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - UCX
  - NVIDIA
---

透過 UCX 傳送／接收資料的 DeepStream extension。GXF 層級的 UCX 見 [[DS800-EXT-13-UCX]]。

## 元件

| 元件 | 說明 |
|---|---|
| `NvDsUcxClientSink` | 以客戶端身分透過 UCX 把資料送出到網路 |
| `NvDsUcxClientSrc` | 以客戶端身分透過 UCX 接收資料 |
| `NvDsUcxServerSink` | 以伺服器身分透過 UCX 送出資料 |
| `NvDsUcxServerSrc` | 以伺服器身分透過 UCX 接收資料 |

## 共通參數

| 參數 | 說明 | 適用 |
|---|---|---|
| `addr` | IP 位址（Sink 為監聽位址；Src 為連線位址） | 全部 |
| `port` | port（預設 7174） | 全部 |
| `buf-type` | UCX 處理的資料類型：0 `nvdsucx-buf-video`、1 `nvdsucx-buf-nv-audio`、2 `nvdsucx-buf-raw-audio`、4 `nvdsucx-buf-text` | 全部 |
| `in` | 靜態輸入，video（NV12、RGBA、I420）；audio 多種格式 | Sink |
| `out` | 靜態輸出，格式同上 | Src |

### Sink 專屬

| 參數 | 說明 |
|---|---|
| `sync` | 依時鐘同步 |
| `max-lateness` | buffer 最多延遲幾 ns 才丟棄（-1 無限） |
| `qos` | 向上游產生 QoS 事件 |
| `async` | 非同步進入 PAUSED |
| `throttle-time`（僅 ServerSink） | 渲染 buffer 之間的間隔（0 停用） |
| `num-conns`（僅 ServerSink） | 處理的客戶端連線數 |

### Src 專屬

| 參數 | 說明 |
|---|---|
| `gpu-id` | GPU ID |
| `nvbuf-memory-type` | 輸出緩衝 `NvBufSurface` 記憶體：0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified |
| `num-nvbuf` | 配置的 NV buffer 數（0 無限） |
| `nvbuf-batch-size` | 一個 NV buffer 的最大批次 |
| `raw-buf-size` | 原始 buffer 大小 |
