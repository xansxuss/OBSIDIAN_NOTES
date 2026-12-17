---
title: "DeepStream 8.0 Plugin Guide — Gst-nvunixfd"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvunixfd.html
author:
published:
created: 2026-11-20
description: Gst-nvunixfd 包含 nvunixfdsink 與 nvunixfdsrc，透過 Unix socket IPC 在行程間共享 GPU 緩衝區
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvunixfd
  - IPC
  - 行程間通訊
  - 零拷貝
---

## 功能概述

Gst-nvunixfd 套件包含兩個互補插件，透過 Unix domain socket IPC 在不同行程或管線之間共享硬體影像緩衝區（`NvBufSurface`），**不複製影像資料**。

| 插件 | 角色 | 說明 |
|------|------|------|
| `nvunixfdsink` | 伺服器（Server） | 將 buffer 資訊（`NvBufSurfaceMapParams`）與可共享的 FD 傳給接收端 |
| `nvunixfdsrc` | 客戶端（Client） | 接收 FD 與 metadata，重建 `NvBufSurface` |

---

## 平台差異

| 平台 | 共享機制 |
|------|---------|
| Jetson | NvBufSurface 中的 `bufferDesc`（DMA-BUF FD） |
| dGPU | 由 CUDA 記憶體衍生的 `cudaIpcMemHandle_t` |

---

## 拓撲支援

| 模式 | 說明 |
|------|------|
| 一對多（1 sink → N src） | 一個伺服器提供多個客戶端 |
| 多對一（N sink → 1 src） | 多個來源匯聚至一個消費者 |

> **限制**：所有管線必須在**同一裝置、同一系統**中運作，且**不支援批次（batched）`NvBufSurface`**

---

## 主要 Gst Properties

| 屬性 | 適用 | 說明 | 預設值 |
|------|------|------|--------|
| `socket-path` | 兩者 | Unix socket 路徑 | 例如 `/tmp/test1` |
| `socket-type` | 兩者 | socket 位址類型（`GUnixSocketAddressType`） | `G_UNIX_SOCKET_ADDRESS_PATH` |
| `gpu-id` | 兩者 | GPU 裝置 ID（僅 dGPU） | — |
| `buffer-copy` | sink | 為每個客戶端複製緩衝區 | false |
| `compute-hw` | sink | 複製運算硬體（0 預設、1 VIC/Jetson、2 GPU） | 0 |
| `buffer-timestamp-copy` | src | 複製接收到的 buffer 時間戳記 | false |
| `meta-serialization-lib` | sink | metadata 序列化函式庫路徑 | null |
| `meta-deserialization-lib` | src | metadata 反序列化函式庫路徑 | null |
| `connection-attempts` | src | 最大連線嘗試次數（-1 無限） | -1 |
| `connection-interval` | src | 連線嘗試間隔（微秒） | 1000000 |

---

## 典型使用場景

```bash
# 伺服器端 pipeline（寫入 socket）
gst-launch-1.0 nvurisrcbin uri=rtsp://... ! nvstreammux ... ! nvinfer ... ! \
  nvunixfdsink socket-path=/tmp/ds_ipc

# 客戶端 pipeline（讀取 socket）
gst-launch-1.0 nvunixfdsrc socket-path=/tmp/ds_ipc ! nvdsosd ! nveglglessink
```

---

## 使用注意

- 文件中 `compute-hw=1` 標示為「VLC」，應為「VIC」的筆誤，使用時請確認
- `buffer-timestamp-copy` 的文件範例有誤，以實際 `gst-inspect` 為準
- `nvurisrcbin` 的 `ipc-socket-path` 屬性即對應此插件的 socket 路徑

---

## 相關筆記

- [[DS800-PG-Gst-nvurisrcbin]] — 來源插件（支援 ipc-socket-path）
- [[DS800-PG-Gst-nvstreamdemux]] — 批次解多工插件
