---
title: DeepStream 7.1 Extensions Manual - NvDsBaseExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsBaseExt.html
author: NVIDIA
published:
created: 2026-11-28
description: DeepStream 基本擴充：I/O 元件、Probe、Connection、NvDsScheduler、DS↔GXF Bridge 與資料轉譯器、Queue / Tee / BufferSync。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - NvDsScheduler
---

# DeepStream 7.1 NvDsBaseExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `56d7e3ec-62c6-4652-bcc8-4f1c3b00df03` |
| 版本 | 1.6.0 |

## 介面

`INvDsKeyboardInput`（`nvdsbase/nvds_keyboard_input.hpp`）—— 鍵盤輸入元件介面

## 元件一覽

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsStaticOutput` / `NvDsDynamicOutput` / `NvDsOnRequestOutput` | INvDsOutput | 靜態 / 執行期建立 / 請求式輸出 |
| `NvDsStaticInput` / `NvDsOnRequestInput` | INvDsInput | 靜態 / 請求式輸入 |
| `NvDsMultiOutput` | INvDsIO | 多來源輸出 |
| `NvDsProbeConnector` | Component | 連接 NvDsProbe 與 INvDsInPlaceDataHandler |
| `NvDsProbe` | INvDsProbe | 在 I/O 上監看 / 修改資料 |
| `NvDsConnection` | INvDsConnection | 連接兩個元素 |
| `NvDsMultiSrcConnection` | INvDsConnection | 多來源輸出 → 聚合器 |
| `NvDsKeyboardInput` | INvDsKeyboardInput | 共用 stdin，回傳可讀 fd |
| `NvDsScheduler` | gxf::System | 建管線、管理狀態與排程 |
| `NvDsToGxfBridge` | Codelet | DeepStream 資料 → GXF |
| `NvGxfToDsBridge` | Codelet | GXF 資料 → DeepStream buffer 推回管線 |
| `NvDsGxf{Object,AudioClassification,OpticalFlow,Segmentation,InferTensor}DataTranslator` | INvDsGxfDataTranslator | DS ↔ GXF 各類資料轉譯 |
| `NvDsQueue` | INvDsElement | queue（下游在獨立執行緒） |
| `NvDsTee` | INvDsElement | 1 對 N |
| `NvDsBufferSync` | INvDsElement | 等上游 buffer 處理完成 |

## 主要參數

| 元件 | 參數 |
|------|------|
| NvDsProbe | `io`、`probe-connector` |
| NvDsConnection | `source`（必填）、`target`（必填）、`source-request-pad-name`、`target-request-pad-name` |
| NvDsMultiSrcConnection | `source`（NvDsMultiOutput）、`target`（NvDsOnRequestInput） |
| NvDsToGxfBridge | `in`、`data-tx`、`frame-tx`、`allocator`、`data-storage-type`（0 kSystem、1 kHost）、`scheduling-term`（必填，AsynchronousSchedulingTerm）、`sync`（依 PTS 同步取幀）、`measure-perf` |
| NvGxfToDsBridge | `frame-rx`（必填）、`data-rx`、`out`、`caps`（非 raw 影音必填）、`data-timeout`（-1 無限等待）、`sys-mem-mode`（0 NvBuffer、1 純 GstBuffer）、`measure-perf` |

### NvDsQueue

| 參數 | 預設 |
|------|------|
| `max-size-buffers` | 200 |
| `max-size-bytes` | 10485760 |
| `max-size-time` | 1000000000（ns） |
| `min-threshold-buffers/bytes/time` | 0 |
| `leaky` | 0（1 upstream、2 downstream） |
| `flush-on-eos` / `silent` | False |

### NvDsTee / NvDsBufferSync

| 元件 | 參數 |
|------|------|
| NvDsTee | `in`、`out-%u`、`allow-not-linked`（False）、`has-chain`（True）、`pull-mode`（0）、`silent`（True） |
| NvDsBufferSync | `in-%u`、`sync-in`、`out` |

## 相關筆記

- [[DS710-GC-08-DS-Components]]
