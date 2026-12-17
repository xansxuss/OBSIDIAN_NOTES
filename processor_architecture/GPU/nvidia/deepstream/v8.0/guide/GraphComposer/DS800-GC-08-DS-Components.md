---
title: "DeepStream 8.0 DeepStream 元件"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Zero_Coding_DS_Components.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream extension 的介面（INvDsElement/IO/Connection/Component/Probe/Action/Signal/PropertyController/ConfigComponent）、資料元件與基本元件（NvDsBaseExt）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - NvDsBaseExt
  - NVIDIA
---

DeepStream／GStreamer pipeline 在 Graph Specification 中的實作方式，是把 GStreamer element 包裝成圖元件（Graph Component），再加上輔助元件，讓圖元件能與 GStreamer pipeline 溝通。

## 介面（Interfaces）

DeepStream extension 針對常用元件類型與功能提供介面（抽象基底型別），讓其他元件能一致地與各種實作互動。介面也是基底型別，registry、composer 等工具可據此篩選、分組元件（例如以介面名稱列出所有繼承它的元件）。這些介面屬於 `NvDsInterfaceExt` extension。

| 介面 | 用途 |
|---|---|
| `INvDsElement` | 代表圖中的一個 GStreamer element（pipeline 的基本處理單元），主要由 `NvDsScheduler` 管理生命週期並組出 pipeline；多數實作是 GStreamer element 的薄包裝，元件參數與 element 屬性一對一對應 |
| `INvDsIO` / `INvDsInput` / `INvDsOutput` | 代表 element 的輸入／輸出（即 GStreamer Pad） |
| `INvDsConnection` | 代表兩個 element 之間的連結（上游 output → 下游 input） |
| `INvDsComponent` | 供與 DeepStream 元件互動的自訂元件使用，在基底上增加 `start()` / `stop()` |
| `INvDsProbe` | 代表 probe（在 I/O 上加 callback，監看資料流或原地修改 buffer） |
| `INvDsInPlaceDataHandler` | 實作 probe callback 的元件所繼承的介面 |
| `INvDsAction` | 代表 GstElement action（觸發 element 動作） |
| `INvDsSignal` | 代表 GstElement signal（element 事件發生時的 callback） |
| `INvDsPropertyController` | 執行時控制 element 屬性 |
| `INvDsConfigComponent` | 設定提供者的樣板基底（打包設定與相關檔案） |

### INvDsElement

必須由具體型別實作的虛擬方法：

| 方法 | 說明 |
|---|---|
| `gxf_result_t create_element()` | 建立 GStreamer element 並回傳狀態 |
| `gxf_result_t bin_add(GstElement *pipeline)` | 把建立好的 element 加入指定 pipeline |
| `GstElement *get_element_ptr()` | 回傳 element 的原始指標 |

### I/O：INvDsIO / INvDsInput / INvDsOutput

I/O 以 element 內的 template 名稱辨識，可用 GStreamer API 以該名稱查詢底層 pad 細節。主要方法：

| 方法 | 說明 |
|---|---|
| `set_template_name(templ)` | 由 `INvDsElement` 元件設定此 I/O 的 template 名稱 |
| `INvDsElement *get_element()` | 取得擁有此 I/O 的 element |
| `get_template_name()` | 取得 template 名稱 |
| `GstPadSPtr get_pad(requested_name)` | 取得底層 GstPad（shared_ptr），各類 I/O 行為見下方「Pad」可用性 |
| `get_all_pads()` | 取得所有底層 GstPad（多／隨需／動態 I/O 可能有多個） |

自訂 extension 幾乎不需實作 I/O 元件，所需具體型別都已在 `NvDsBaseExt` 提供。

### 連結：INvDsConnection

由 `NvDsScheduler` 在建構 pipeline 時用來連結 element；自訂元件通常不需實作。上游元件的 output 接到連結元件的 `source` 參數，下游的 input 接到 `target` 參數。

| 方法 | 說明 |
|---|---|
| `gxf_result_t connect()` | 連結 source 與 target I/O |
| `void disconnect()` | 解除連結 |
| `bool is_io_compatible(io, gstpad)` | 檢查 I/O 與另一端是否相容 |
| `on_pad_added / on_pad_removed / on_no_more_pads` | 動態 I/O 新增、移除 pad 或不會再新增 pad 時的通知 |

### INvDsComponent

自訂元件與圖中 DeepStream 元件協作時使用。`start()` 被呼叫時代表圖中其他元件都已初始化、底層 pipeline 已建好，可安全呼叫其他元件的 API；`stop()` 在 pipeline 停止後、元件反初始化前呼叫。

### Probe 與 `INvDsInPlaceDataHandler`

`INvDsProbe` 只負責安裝 probe，通常只有 `NvDsScheduler` 用到。想監看資料流或原地修改資料的元件須繼承 `INvDsInPlaceDataHandler`，並實作（可擇一）：

| 方法 | 說明 |
|---|---|
| `bool handle_buffer(GstPad *pad, Entity buffer_data)` | 處理 buffer |
| `bool handle_event(GstPad *pad, GstEvent *event)` | 處理 event |
| `bool handle_query(GstPad *pad, GstQuery *query)` | 處理 query |

回傳 `true` 表示放行，`false` 表示在此丟棄。`buffer_data` 是一個 Entity，內含的 data component 以下列 key 取得（依 I/O 的資料型態不一定都存在，使用前必須先檢查是否存在）：

| Key | 值型別 |
|---|---|
| `BUF_DATA_KEY_GST_BUFFER` | `GstBufferHandle` |
| `BUF_DATA_KEY_NVBUFSURFACE` | `NvBufSurfaceHandle` |
| `BUF_DATA_KEY_NVBUFAUDIO` | `NvBufAudioHandle` |
| `BUF_DATA_KEY_GST_VIDEO_BATCH_META` | `NvDsBatchMetaHandle` |
| `BUF_DATA_KEY_GST_AUDIO_BATCH_META` | `NvDsBatchMetaHandle` |

此類元件須登錄 `NvDsProbeConnector` 型別的 handle 參數，並在 `initialize()` 呼叫 `set_handler()` 與 `set_flags()`。GStreamer query／event 的 API 見 GStreamer 官方文件（design 的 query、event 與 `GstQuery`、`GstEvent` 頁面）。

### Action、Signal、PropertyController

三者都是「輔助元件」，只提供觸發／回呼／控制的原型，並負責把雙方連起來；實際觸發或處理的邏輯要由自訂元件另外實作。

- **Action**：支援 action 的 `INvDsElement` 元件有對應的 `INvDsAction` 具體型別（提供觸發方法）。觸發者登錄該型別的 handle 參數；回應者也要被連接到同一個 action 元件。
- **Signal**：回呼的處理者必須實作該 signal 型別提供的 `Handler` 介面（例如 `NvDsModelUpdatedSignal::Handler`），登錄 `Handle<該 signal>` 參數並呼叫 `set_handler()`。
- **PropertyController**：例如要控制 `NvDsOSD` 屬性，自訂元件要有 `Handle<NvDsOSDPropertyController>` 參數，且該 controller 元件必須加入圖並連到 `NvDsOSD`。

### 設定元件：INvDsConfigComponent

作為其他元件之設定提供者（設定集合、相關檔案、二進位檔等）的基底，目的：

- 簡化一組固定於某個使用情境之參數的指定；
- 把相關資產（模型檔、自訂函式庫）打包在一起；
- 部署時不必事先知道檔案路徑，不必在 yaml 中寫死——因為檔案隨 extension 函式庫封裝，元件可在執行時以相對於 extension 的路徑解析。

這是樣板型別，提供標準虛擬方法 `fill_config(Config *config)` 與輔助函式 `get_absolute_path()`。要讀取設定的元件須宣告含所需欄位的結構並特化樣板；提供者須繼承特化後的樣板並實作 `fill_config()`。目前有三種設定介面：

| 介面 | 使用者 | 欄位 |
|---|---|---|
| `INvDsInferModelConfigComponent` | `NvDsInferVideo`、`NvDsInferAudio`（handle 參數 `infer-model-config`） | `config_file_path`（nvinfer 設定檔絕對路徑）、`model_engine_path`（預先產生的 TensorRT engine，選用） |
| `INvDsVideoTemplatePluginConfigComponent` | `NvDsVideoTemplate`（`video-template-config`） | `customlib_name`（自訂函式庫絕對路徑）、`customlib_props`（傳給函式庫的名稱／值屬性） |
| `INvDsAudioTemplatePluginConfigComponent` | `NvDsAudioTemplate`（`audio-template-config`） | 同上 |

實作 `INvDsInferModelConfigComponent` 的元件是模型設定提供者，會把 Gst-nvinfer／Gst-nvinferaudio 的設定檔連同模型檔一起封裝。

## 資料元件（Data Components）

以 Entity 的一部分傳遞，不必固定結構或函式原型，可避免 API 相容性問題。

| 元件 | 包裝的指標 | 常用 key |
|---|---|---|
| `GstBufferHandle` | `GstBuffer`（GStreamer buffer） | `BUF_DATA_KEY_GST_BUFFER` |
| `NvBufSurfaceHandle` | `NvBufSurface`（批次影像幀） | `BUF_DATA_KEY_NVBUFSURFACE` |
| `NvBufAudioHandle` | `NvBufAudio`（批次音訊資料） | `BUF_DATA_KEY_NVBUFAUDIO` |
| `NvDsBatchMetaHandle` | `NvDsBatchMeta`（批次影像幀或音訊的中繼資料） | `BUF_DATA_KEY_GST_VIDEO/AUDIO_BATCH_META` |

## 基本元件（`NvDsBaseExt`）

建立任何 DeepStream 圖都需要的具體元件。

### I/O

I/O 由 template 定義：方向（input／output）、可用性、流經的資料格式；以 template 名稱辨識。可用性分四種：

| 可用性 | 說明 |
|---|---|
| Static | 一律存在；`get_pad()` 永遠回傳該單一 GstPad，忽略 `requested_name` |
| OnRequest | 需由應用向 element 請求，例如聚合多路來源的 `NvDsStreamMux` |
| Dynamic | element 在執行時滿足條件才提供，例如 `NvDsSingleSrcInput` 讀取 FILE／RTSP 時才決定有無影像／音訊 |
| Multi | 專為輸出多路來源之元件設計：對外是單一 I/O，內部把每個來源的輸出分組 |

具體型別：`NvDsStaticOutput`、`NvDsOnRequestOutput`、`NvDsDynamicOutput`、`NvDsMultiOutput`、`NvDsStaticInput`、`NvDsOnRequestInput`。element 元件為其支援的每個 I/O template 提供對應型別的 handle 參數；連接 element、原地處理資料等互動都透過它。

### 連結（Connections）

- `NvDsConnection`：連結任何 output 到任何 input（`NvDsMultiOutput` 除外），有 `source` 與 `target` 兩個 handle 參數。
- `NvDsMultiSrcConnection`：專為可變數量來源與執行時動態增減來源而設計，只能用來連結 `NvDsMultiOutput`。

### Probe

- `NvDsProbe`：攔截流經 I/O 的資料（buffer／event／query），資料到達時呼叫目標處理元件的 callback。
- `NvDsProbeConnector`：把 `NvDsProbe` 連到實作 `INvDsInPlaceDataHandler` 的目標元件。

| 方法 | 說明 |
|---|---|
| `set_handler / get_handler` | 設定／取得處理 callback 的元件（須由 `INvDsInPlaceDataHandler` 元件呼叫） |
| `set_flags / get_flags` | 設定／取得要接收的資訊種類 |
| `set_io / get_io` | 設定／取得所連 I/O（由 `NvDsProbe` 呼叫） |

旗標為下列的位元 OR 組合：

| 旗標 | 說明 |
|---|---|
| `NvDsProbeFlags::NONE` | 不處理任何資料 |
| `BUFFER` | 處理 buffer |
| `EVENT` | 處理 event |
| `QUERY` | 處理 query |

### NvDsScheduler

負責建立底層 pipeline 並管理其狀態、連結與排程圖中元件、管理元件生命週期，也處理 pipeline 的訊息與狀態。圖中**必須有且只能有一個** `NvDsScheduler`，否則 DeepStream 元件不會被排程。

延伸閱讀：[[DS800-GC-07-Developing-DS-Extensions]]（範例程式）、[[DS800-GC-09-GXF-Internals]]、[[DS800-GC-10-Graph-Execution-Engine]]。
