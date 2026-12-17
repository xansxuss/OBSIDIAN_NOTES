---
title: "DeepStream 8.0 NvDsBaseExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsBaseExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 基本元件：I/O（Static/Dynamic/OnRequest Output/Input）、連接、Probe、GXF橋接、Queue、Tee與排程器
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GraphComposer
  - NVIDIA
---

建構 DeepStream 圖所需的基本元件。

## 介面

`INvDsKeyboardInput`（基底 Component）：鍵盤輸入元件的介面。

## I/O 元件

這些元件作為 `INvDsElement` 的輸入／輸出端點，無參數。

| 元件 | 基底 | 說明 |
|---|---|---|
| `NvDsStaticOutput` | `INvDsOutput` | 靜態（永遠存在）的輸出 |
| `NvDsDynamicOutput` | `INvDsOutput` | 執行期才動態出現的輸出 |
| `NvDsOnRequestOutput` | `INvDsOutput` | 須向元素請求才有的輸出 |
| `NvDsStaticInput` | `INvDsInput` | 靜態輸入 |
| `NvDsOnRequestInput` | `INvDsInput` | 元素依請求才接受的輸入 |
| `NvDsMultiOutput` | `INvDsIO` | 從多個來源產生資料的輸出 |

## 連接與探針

| 元件 | 說明 | 參數 |
|---|---|---|
| `NvDsConnection` | 連接兩個 `INvDsElement` 元件 | `source`（`INvDsOutput`）、`source-request-pad-name`（向 `NvDsOnRequestOutput` 請求 pad 時的名稱）、`target`（`INvDsInput`）、`target-request-pad-name` |
| `NvDsMultiSrcConnection` | 把多來源輸出的元件連到聚合元件 | `source`（`NvDsMultiOutput`）、`target`（`NvDsOnRequestInput`） |
| `NvDsProbe` | 探測某個 I/O，監看並就地修改流經的資料 | `io`（`INvDsIO`）、`probe-connector`（`NvDsProbeConnector`） |
| `NvDsProbeConnector` | `NvDsProbe` 與實作 `INvDsInPlaceDataHandler` 的元件之間的連接元件 | — |
| `NvDsKeyboardInput` | 鍵盤輸入輔助元件，在多元件間共用 stdin 輸入，回傳可讀取的 `fd` | — |
| `NvDsScheduler` | DeepStream 排程器（基底 `System`）：建構圖（管線）、管理狀態並排程 DeepStream 元件 | — |

## GXF 橋接

### NvDsToGxfBridge

從 DeepStream 管線取出資料並轉成 GXF 資料結構（Codelet）。

| 參數 | 說明 | 預設 |
|---|---|---|
| `allocator` | Allocator handle | — |
| `data-storage-type` | 資料元件記憶體：0 kSystem、1 kHost | 0 |
| `data-tx` / `frame-tx` | 傳送資料／frame 的 Transmitter | — |
| `in` | `NvDsStaticInput`，支援 audio、video | — |
| `measure-perf` | 啟用橋接效能量測 | False |
| `scheduling-term` | `AsynchronousSchedulingTerm` | — |
| `sync` | 是否依 frame PTS 同步地從 Gst 管線取 frame | False |

### NvGxfToDsBridge

把 GXF 資料結構轉成 DeepStream buffer 與 metadata，推進 DeepStream 管線（Codelet）。

| 參數 | 說明 | 預設 |
|---|---|---|
| `caps` | 設定在底層 source 元素的 GStreamer caps；收到的 frame 不是原始音訊／視訊時必填 | — |
| `data-rx` / `frame-rx` | 接收資料／frame 的 Receiver | — |
| `data-timeout` | 收到 frame 訊息後，等待資料訊息的時間（ns）；-1 為無限等待 | -1 |
| `measure-perf` | 啟用效能量測 | False |
| `out` | `NvDsStaticOutput`，支援 audio、video | — |
| `sys-mem-mode` | 收到記憶體儲存的音視訊 frame 時：0 轉成 Nv Buffer、1 轉成純 Gst buffer | — |

### 資料轉換器

皆基底於 `INvDsGxfDataTranslator`，負責 DeepStream 與 GXF 資料結構互轉：`NvDsGxfObjectDataTranslator`（物件）、`NvDsGxfAudioClassificationDataTranslator`（音訊分類）、`NvDsGxfOpticalFlowDataTranslator`（光流）、`NvDsGxfSegmentationDataTranslator`（分割）、`NvDsGxfInferTensorDataTranslator`（推論 tensor）。

## 通用元素

### NvDsQueue

簡單的資料佇列，把下游元件的處理移到獨立執行緒。

| 參數 | 說明 | 預設 |
|---|---|---|
| `flush-on-eos` | 收到 EOS 時丟棄佇列資料 | False |
| `leaky` | 佇列漏失位置：0 無、1 上游、2 下游 | 0 |
| `max-size-buffers` | 最大 buffer 數（0 停用） | 200 |
| `max-size-bytes` | 最大資料量（bytes） | 10485760 |
| `max-size-time` | 最大資料時間（ns） | 1000000000 |
| `min-threshold-buffers/bytes/time` | 允許讀取所需的最小量（0 停用） | 0 |
| `silent` | 抑制佇列訊號 | False |
| `in` / `out` | 靜態輸入／輸出（任何格式） | — |

### NvDsTee

1 對 N 的分流元素。

| 參數 | 說明 | 預設 |
|---|---|---|
| `allow-not-linked` | 沒有 source pad 或全未連接時仍回傳 `GST_FLOW_OK` | False |
| `has-chain` | 檢查元素能否以 push 模式運作 | True |
| `pull-mode` | pull 模式行為：0 never、1 single | 0 |
| `silent` | 不產生 `last_message` 事件 | True |
| `in` / `out-%u` | 靜態輸入／on-request 輸出 | — |

### NvDsBufferSync

確保上游元件對 src pad 收到的 buffer 已處理完成；適用於同一個 buffer 同時提供給多個元素的情況。參數：`in-%u`（on-request 輸入）、`sync-in`（靜態輸入）、`out`（靜態輸出）。

相關：[[DS800-GC-08-DS-Components]]（INvDsElement 等介面）、[[DS800-EXT-30-NvDsSample]]。
