---
title: DeepStream 6.4 Extensions Manual - NvDsTritonExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsTritonExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvDsTriton元件：包裝nvinferserver(queue→nvinferserver)在DeepStream管線中以Triton推論。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvinferserver
  - Triton
---

# DeepStream 6.4 NvDsTritonExt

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

> dGPU 上 Triton 只有 Docker 形式（`nvcr.io/nvidia/deepstream:6.4-triton-multiarch`），需在容器內執行。

## 相關筆記

- [[DS640-PG-Gst-nvinferserver]]
- [[DS640-EXT-06-NvTritonExt]]
