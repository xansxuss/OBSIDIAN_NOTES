---
title: DeepStream 7.1 Extensions Manual - GXF Stream Sync
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/StreamSync.html
author: NVIDIA
published:
created: 2026-11-28
description: GxfStreamExtension：讓兩個 CUDA codelet 透過共享同步物件在 GPU 端非同步等待，不需 CPU wait。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - CUDA
  - NvSciSync
---

# DeepStream 7.1 GXF Stream Sync

## 中繼資料

| 欄位 | 值 |
|------|----|
| 名稱 | GxfStreamExtension |
| UUID | `918e6ad7-8e1a-43aa-9b49-251d4b6072b0` |
| 版本 | 0.5.0 |

## 概念

- **signaler**：送出 GPU 工作並 signal 同步物件
- **waiter**：等待同步物件後送出自己的工作
- 雙方共用一個同步物件，以 fence 追蹤 CUDA stream 上的工作完成
- signal / wait 呼叫**立即返回**，等待在 GPU 上非同步進行 → 省去 CPU 阻塞

## 元件：`nvidia::gxf::GxfStreamSync`

- Component ID：`0011bee7-5d53-43ee-aafa-61485a436bc4`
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
  type: nvidia::gxf::StreamSync      # 文件元件名為 GxfStreamSync，範例寫 StreamSync，以實際 build 為準
  parameters:
    signaler: 1                      # CUDA
    waiter: 3                        # CUDA（列舉值官方未詳述）
- name: pool
  type: nvidia::gxf::BlockMemoryPool
  parameters:
    storage_type: 1                  # device
```
