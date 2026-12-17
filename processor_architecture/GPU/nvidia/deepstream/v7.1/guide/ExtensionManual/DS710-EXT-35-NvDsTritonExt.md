---
title: DeepStream 7.1 Extensions Manual - NvDsTritonExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsTritonExt.html
author: NVIDIA
published:
created: 2026-11-28
description: NvDsTriton 元件：包裝 nvinferserver（queue → nvinferserver）在 DeepStream 管線中以 Triton 推論。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvinferserver
  - Triton
---

# DeepStream 7.1 NvDsTritonExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `68de050b-138f-4f60-af99-e74125ab929e` |
| 版本 | 1.6.0 |

## `nvidia::deepstream::NvDsTriton`（INvDsElement）

內部管線 `queue → nvinferserver`。

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `config-file-path` | FILE（必填） | — | nvinferserver 設定檔 |
| `batch-size` | UINT64 | 1 | 最大 batch |
| `process-mode` | INT64 | 1 | 1 primary、2 secondary |
| `unique-id` | UINT64 | 15 | |
| `interval` | UINT64 | 0 | 跳過 batch 數 |
| `infer-on-gie-id` | INT64 | -1 | |
| `infer-on-class-ids` | STRING | — | 冒號分隔 |
| `filter-out-class-ids` | STRING | — | 分號分隔 |
| `input-tensor-meta` | BOOL | — | 使用前處理 tensor meta |
| `output-tensor-meta` / `output-instance-mask` / `raw-output-file-write` | BOOL | False | |
| `model-engine-file` | FILE | — | |
| `gpu-id` | UINT64 | 0 | |
| `video-in` / `video-out` | Handle | — | NV12、RGBA |

> dGPU 上 Triton 只有 Docker 形式，需在 Container Builder 建立的容器內執行（見 [[DS710-GC-05-Reference-Graphs]] deepstream-triton）。

## 相關筆記

- [[DS710-PG-Gst-nvinferserver]]
- [[DS710-EXT-06-NvTritonExt]]
