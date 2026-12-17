---
title: DeepStream 6.4 Extensions Manual - GXF Stream Sync
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/StreamSync.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GxfStreamExtension：讓兩個CUDA codelet透過共享同步物件在GPU端非同步等待，不需CPU wait。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - CUDA
  - NvSciSync
---

# DeepStream 6.4 GXF Stream Sync

## 概念

- **signaler**：送出 GPU 工作並 signal 同步物件
- **waiter**：等待同步物件後送出自己的工作
- 雙方共用一個同步物件，以 fence 追蹤 CUDA stream 上的工作完成
- signal / wait 呼叫**立即返回**，等待在 GPU 上非同步進行 → 省去 CPU 阻塞

## 元件：`nvidia::gxf::GxfStreamSync`

- 基底：`nvidia::gxf::Component`；定義於 `gxf/stream/stream_nvscisync.hpp`

| 參數 | 型別 | 說明 |
|------|------|------|
| `signaler` | INT32 | signaler 類型 |
| `waiter` | INT32 | waiter 類型 |
| `signaler_device_id` | INT32 | signaler 所在裝置 |
| `waiter_device_id` | INT32 | waiter 所在裝置 |

## 使用流程

1. **Signaler**：配置同步物件 → 附到輸出訊息 → 在 CUDA stream 送工作 → `signalSemaphore()` → 發佈訊息
2. **Waiter**：收訊息 → 找出 StreamSync handle → `waitSemaphore()` → 在相同或不同 stream 送工作

```yaml
- name: stream_sync
  type: nvidia::gxf::StreamSync
  parameters:
    signaler: 1                      # CUDA
    waiter: 3                        # CUDA
- name: pool
  type: nvidia::gxf::BlockMemoryPool
  parameters:
    storage_type: 1                  # device
```

## 相關筆記

- [[DS640-EXT-01-CudaExtension]]
