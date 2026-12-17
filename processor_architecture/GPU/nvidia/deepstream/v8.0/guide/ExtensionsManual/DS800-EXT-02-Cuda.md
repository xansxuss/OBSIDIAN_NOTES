---
title: "DeepStream 8.0 CudaExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/CudaExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF CUDA extension：CudaStream/CudaStreamPool/CudaEvent/CudaStreamSync/CudaAllocator/StreamOrderedAllocator 元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - CUDA
  - NVIDIA
---

CUDA 運算相關操作的 extension（UUID `d63a98fa-7882-11eb-a917-b38f664f399c`，版本 2.6.0）。

## 元件

### nvidia::gxf::CudaStream

保存並提供原生 `cudaStream_t` 的存取。

- 其 handle 必須由 `CudaStreamPool` 配置；生命週期直到呼叫 `CudaStreamPool.releaseStream()` 明確回收，或 CudaStreamPool 被反初始化時才結束。
- 呼叫 `stream()` 取得原生 `cudaStream_t` 以提交 GPU 工作。提交後 GPU 會接管輸入的 tensor／buffer 並持續使用，因此要避免主機端過早釋放這些仍被使用的資源。
- 圖中所有 CUDA 操作之後，**必須**接一個 `CudaStreamSync`。

### nvidia::gxf::CudaStreamId

保存 CUDA stream 的 ID，用來推導出 `CudaStream` handle；其 `stream_cid` 應為某個 `CudaStream` 的元件 ID。

### nvidia::gxf::CudaEvent

保存並提供原生 `cudaEvent_t` 的存取。建立後須以 `init(flags, dev_id)` 初始化原生事件，或以 `initWithEvent(event, dev_id, free_fnc)` 設定第三方事件。

### nvidia::gxf::CudaStreamPool

配置 `CudaStream`（基底型別 `Allocator`）。必須明確呼叫 `allocateStream()` 才能取得有效的 `CudaStream` handle；所配置的 stream 由它持有，直到明確 `releaseStream(stream)` 或 pool 被反初始化。

| 參數 | 說明 | 型別 | 預設 |
|---|---|---|---|
| `dev_id` | GPU 裝置 ID | INT32 | 0 |
| `stream_flags` | 建立 CUDA stream 的旗標值 | INT32 | 0 |
| `stream_priority` | 建立 CUDA stream 的優先權 | INT32 | 0 |
| `reserved_size` | 預留大小 | INT32 | 1 |
| `max_size` | 最大 stream 數量 | INT32 | 0（不限） |

### nvidia::gxf::CudaStreamSync

同步訊息 entity 所攜帶的所有 CUDA stream。此 codelet 必須接在所有 CUDA 運算 codelet 之後：收到訊息時，找出其中所有 `CudaStreamId`，取出各 `CudaStream` 並同步等待，再把訊息往下游送（基底型別 `Codelet`）。

> [!NOTE]
> 使用 `CudaStream.record()` 時，圖中**必須**設有 `CudaStreamSync`，否則可能造成記憶體洩漏。

| 參數 | 說明 | 型別／旗標 |
|---|---|---|
| `rx` | 接收所有攜帶 `CudaStreamId` 之訊息的 Receiver | HANDLE（Receiver），必填 |
| `tx` | 把訊息送往下游的 Transmitter | HANDLE（Transmitter），選用 |

### nvidia::gxf::CudaAllocator

`RMMAllocator` 與 `StreamOrderedAllocator` 的基底類別（基底型別 `Allocator`）。

### nvidia::gxf::StreamOrderedAllocator

在 GPU 裝置上以 stream 排序方式配置記憶體（基底型別 `CudaAllocator`）。

| 參數 | 說明 | 型別 | 預設 |
|---|---|---|---|
| `gpu_device` | 用來配置 CUDA 記憶體的 GPU 裝置資源 | HANDLE（`GPUDevice`） | — |
| `device_memory_initial_size` | 裝置記憶體資源的初始 pool 大小；字串，數字加選用單位（B、KB、MB、GB…），無單位則為位元組 | STRING | 非 Jetson「16MB」／Jetson「8MB」 |
| `device_memory_max_size` | pool 大小上限，格式同上 | STRING | 非 Jetson「32MB」／Jetson「16MB」 |
| `release_threshold` | pool 快取的記憶體量上限，格式同上 | STRING | 0 |

相關：[[DS800-EXT-03-StreamSync]]、[[DS800-EXT-04-Standard]]。
