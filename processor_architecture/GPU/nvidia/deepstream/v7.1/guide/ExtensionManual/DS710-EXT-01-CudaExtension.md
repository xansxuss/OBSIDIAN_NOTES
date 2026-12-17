---
title: DeepStream 7.1 Extensions Manual - CudaExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/CudaExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF CUDA 擴充：CudaStream / CudaEvent 資源、CudaStreamPool、CudaStreamSync 與 stream-ordered 記憶體配置器。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - CUDA
---

# DeepStream 7.1 CudaExtension

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `d63a98fa-7882-11eb-a917-b38f664f399c` |
| 版本 | 2.6.0 |
| 作者 / 授權 | NVIDIA / LICENSE |

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `nvidia::gxf::CudaStream` | — | 持有原生 `cudaStream_t` |
| `nvidia::gxf::CudaStreamId` | — | 存 stream ID，用來查找 CudaStream handle（放在訊息中傳遞） |
| `nvidia::gxf::CudaEvent` | — | 持有原生 `cudaEvent_t` |
| `nvidia::gxf::CudaStreamPool` | Allocator | 配置並管理 CudaStream entity，直到釋放或 pool 停用 |
| `nvidia::gxf::CudaStreamSync` | Codelet | 同步訊息帶來的 CUDA stream；**必須放在圖中所有 CUDA 操作之後** |
| `nvidia::gxf::CudaAllocator` | Allocator | CUDA 記憶體配置器基底（RMMAllocator、StreamOrderedAllocator） |
| `nvidia::gxf::StreamOrderedAllocator` | CudaAllocator | 以 stream-ordered 語意配置 GPU 記憶體 |

## 參數

### CudaStreamPool

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `dev_id` | INT32 | 0 | GPU 編號 |
| `stream_flags` | INT32 | 0 | 建立 stream 的旗標 |
| `stream_priority` | INT32 | 0 | stream 優先權 |
| `reserved_size` | INT32 | 1 | 預先保留數量（官方說明文字誤植為檔名） |
| `max_size` | INT32 | 0 | stream 上限，0 = 不限 |

### CudaStreamSync

| 參數 | 型別 | 說明 |
|------|------|------|
| `rx` | Handle\<Receiver\>（必填） | 接收帶 CudaStreamId 的訊息 |
| `tx` | Handle\<Transmitter\>（選填） | 往下游傳送 |

### StreamOrderedAllocator

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `gpu_device` | Handle\<GPUDevice\>（必填） | — | 配置記憶體的 GPU |
| `device_memory_initial_size` | STRING | 16MB（Jetson 8MB） | pool 初始大小，可用 B/KB/MB/GB/TB |
| `device_memory_max_size` | STRING | 32MB（Jetson 16MB） | pool 上限 |
| `release_threshold` | STRING | 0 | pool 最多快取量 |

## 使用重點

- 典型流程：`CudaStreamPool` 配 stream → codelet 在 stream 上排工作並把 `CudaStreamId` 放進輸出訊息 → 最後由 `CudaStreamSync` 同步
- 配合 [[DS710-EXT-02-StreamSync]] 可做 GPU 端非阻塞同步
