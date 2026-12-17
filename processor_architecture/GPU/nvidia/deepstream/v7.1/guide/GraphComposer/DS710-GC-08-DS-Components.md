---
title: DeepStream 7.1 DeepStream Components (Graph Composer)
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Zero_Coding_DS_Components.html
author: NVIDIA
published:
created: 2026-11-28
description: Graph Composer 中 DeepStream 元件類型：介面、資料元件、I/O 可用性、連線、probe、NvDsScheduler、action/signal/property controller 與設定提供者。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF
---

# DeepStream 7.1 DeepStream Components

DeepStream / GStreamer 管線以 Graph 規格實作：把 GStreamer element 包成 component，再加輔助 component 讓圖元件能與 GStreamer 管線溝通。

## 一、元件分類

| 類別 | Extension | 用途 |
|------|-----------|------|
| 介面（抽象基底） | NvDsInterfaceExt | 共通契約；**不出現在 Composer 拖放清單** |
| 資料元件 | NvDsInterfaceExt | 以 key 在 entity 中傳遞 buffer、batch meta、frame |
| 基本元件 | NvDsBaseExt | 具體 I/O、連線、probe、scheduler |
| 元素 / 功能元件 | 各 extension | 包裝 GStreamer element，或提供 action、signal、屬性控制、設定 |

## 二、介面

| 介面 | 角色 |
|------|------|
| `INvDsElement` | 包裝 GStreamer element：`create_element()`、`bin_add()`、`get_element_ptr()`（主要給 NvDsScheduler 用） |
| `INvDsIO` / `INvDsInput` / `INvDsOutput` | element pad；方向以元件自身角度 |
| `INvDsConnection` | 上游 output 連下游 input：`connect()`、`disconnect()`、`is_io_compatible()`、`on_pad_added()`、`on_pad_removed()`、`on_no_more_pads()` |
| `INvDsComponent` | 在 Component 上加 `start()` / `stop()`；`start()` 在管線建好後執行，可安全呼叫其他元件 |
| `INvDsProbe` | 在 I/O 上裝 probe 監看 / 修改資料 |
| `INvDsInPlaceDataHandler` | probe callback：`handle_buffer()`、`handle_event()`、`handle_query()`；回傳 false 丟棄 |
| `INvDsAction` | 觸發元素 action 的原型 |
| `INvDsSignal` | 元素 callback 原型與設定方式 |
| `INvDsPropertyController` | 執行期屬性的型別化 get/set |
| `INvDsConfigComponent<T>` | 設定提供者範本：`fill_config(Config*)`、`get_absolute_path()` |
| `INvDsInferModelConfigComponent` | 模型設定：`config_file_path`、`model_engine_path`（選用） |
| `INvDsVideo/AudioTemplatePluginConfigComponent` | `customlib_name`、`customlib_props` |

## 三、資料元件（以 key-value 存在 entity，使用前先檢查 key）

| 資料元件 | 包裝 | Key |
|---------|------|-----|
| `GstBufferHandle` | GstBuffer | `BUF_DATA_KEY_GST_BUFFER` |
| `NvBufSurfaceHandle` | NvBufSurface（批次影像） | `BUF_DATA_KEY_NVBUFSURFACE` |
| `NvBufAudioHandle` | NvBufAudio（批次音訊） | `BUF_DATA_KEY_NVBUFAUDIO` |
| `NvDsBatchMetaHandle` | NvDsBatchMeta | `BUF_DATA_KEY_GST_VIDEO_BATCH_META` / `..._AUDIO_BATCH_META` |

> ⚠️ 官方頁面兩處 key 名稱不一致（`BUF_DATA_KEY_VIDEO_BATCH_META` vs `BUF_DATA_KEY_GST_VIDEO_BATCH_META`），以標頭為準。

## 四、I/O 元件

| 可用性 | 行為 | 例 | `get_pad()` |
|--------|------|----|-------------|
| Static | 一直存在 | 單一輸出 pad | 回傳該 pad，忽略 `requested_name` |
| OnRequest | 每個連線請求一個 pad | NvDsStreamMux、NvDsTee | 需要時建立（指定或自動命名），失敗回 NULL |
| Dynamic | 條件成立時執行期建立 | NvDsSingleSrcInput | 依名稱取既有 pad，**必填** `requested_name` |
| Multi | 一個 I/O 代表一組各來源 pad | NvDsMultiSrcInput | 同 Dynamic |

| 型別 | 方向 | 可用性 |
|------|------|-------|
| `NvDsStaticOutput` / `NvDsOnRequestOutput` / `NvDsDynamicOutput` / `NvDsMultiOutput` | Output | 依名稱 |
| `NvDsStaticInput` / `NvDsOnRequestInput` | Input | 依名稱 |

## 五、連線

| 元件 | 參數 | 用途 |
|------|------|------|
| `NvDsConnection` | `source`、`target` | 任意 output → input（`NvDsMultiOutput` 除外） |
| `NvDsMultiSrcConnection` | `source`（NvDsMultiOutput）、`target`（NvDsOnRequestInput） | 多來源輸出接到聚合器（如 StreamMux），可執行期增減來源 |

## 六、Probe

- `NvDsProbe`：`io`（要 probe 的 I/O）、`probe-handler`（`NvDsProbeConnector`）
- `NvDsProbeConnector`：`set_handler()` / `get_handler()`、`set_flags()` / `get_flags()`、`set_io()` / `get_io()`
- 旗標：`NONE`、`BUFFER`、`EVENT`、`QUERY`
- 處理元件註冊 `NvDsProbeConnector` 參數，在 `initialize()` 呼叫 `set_handler()` 與 `set_flags()`

## 七、NvDsScheduler

- 建立並管理管線與狀態、連接與排程元件、管理生命週期、設定 probe handler
- **每張圖必須有一個**，否則 DeepStream 元件不會被排程
- 多個時只執行一個，其餘略過

## 八、Action / Signal / Property Controller

| 元件 | 類型 | 掛在 | 方法 / callback |
|------|------|------|---------------|
| `NvDsRecordAction` | Action | `NvDsMultiSrcInputWithRecord` 的 `record-action` | `start_record()`、`stop_record()`、`take_snapshot()` |
| `NvDsModelUpdateSignal` | Signal | `NvDsInfer` 的 `model-updated-signal` | `on_model_updated(int errorCode, char *configFilePath)` |
| `NvDsOSDPropertyController` | 屬性控制 | `NvDsOSD` 的 `property-controller` | NvDsOSD 屬性 get/set |

接線模式：兩端各註冊該輔助型別的 handle 參數 → 把輔助元件加入圖並同時接到兩端；Signal 的處理端還要實作 Handler 介面並呼叫 `set_handler()`。

## 九、設定提供者

| 介面 | 使用元件 | 參數 | 欄位 |
|------|---------|------|------|
| `INvDsInferModelConfigComponent` | NvDsInferVideo / Audio | `infer-model-config` | `config_file_path`、`model_engine_path` |
| `INvDsVideoTemplatePluginConfigComponent` | NvDsVideoTemplate | `video-template-config` | `customlib_name`、`customlib_props` |
| `INvDsAudioTemplatePluginConfigComponent` | NvDsAudioTemplate | `audio-template-config` | 同上 |

提供者打包自身資產，以 `get_absolute_path()` 相對 extension 二進位解析路徑。

## 相關筆記

- [[DS710-GC-07-Developing-DS-Extensions]]
- [[DS710-GC-04-Create-AI-App]]
