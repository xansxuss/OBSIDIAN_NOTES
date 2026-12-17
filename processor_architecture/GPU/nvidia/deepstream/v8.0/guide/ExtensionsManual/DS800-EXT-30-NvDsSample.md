---
title: "DeepStream 8.0 NvDsSampleExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsSampleExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 範例元件：probe 建立訊息 metadata、來源增減、template 函式庫與雲端 smart record 觸發／訊息產生
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Sample
  - NVIDIA
---

示範各種 DeepStream 介面與元件用法的範例元件。

## 元件

| 元件 | 基底 | 說明 | 參數 |
|---|---|---|---|
| `NvDsSampleProbeMessageMetaCreation` | `INvDsInPlaceDataHandler` | 示範建立 `NvDsEventMsgMeta` 以傳送訊息到雲端的 probe（官方註明僅為暫時性實作） | `car-color-unique-id`、`car-make-unique-id`、`vehicle-type-unique-id`（對應分類用 `NvDsInferVideo` 的 unique ID）、`generate-dummy-data`（產生假資料；False 則使用管線產生的 metadata）、`probe-connector` |
| `NvDsSampleSourceManipulator` | `INvDsComponent` | 示範執行期新增／移除來源 | `interval-sec`（新增／移除間隔秒數，10）、`max-num-sources`（最多新增來源數，4）、`source-manip-action`（`NvDsSourceManipulationAction`）、`uri`（要加入的 URI，同一 URI 會重複加入） |
| `NvDsSampleVideoTemplateLib` | `INvDsVideoTemplatePluginConfigComponent` | 示範視訊 template 外掛設定元件：縮放 video frame | `scale-factor`（1.0） |
| `NvDsSampleAudioTemplateLib` | `INvDsAudioTemplatePluginConfigComponent` | 示範音訊 template 外掛設定元件：對輸入音訊加雜訊 | `noise-factor`（1.0） |
| `NvDsSampleC2DSmartRecordTrigger` | `INvDsComponent` | 示範雲端到裝置（C2D）通訊與訊息處理，依收到的訊息觸發 smart record 開始／停止 | `msg-rx`（`NvDsMsgRelayReceiver`）、`msgconv-config`（含感測器資訊的 `NvDsMsgConv` 設定檔）、`smart-record-action`（`NvDsMultiSourceSmartRecordAction`）、`smart-record-done-signal`（`NvDsSrDoneSignal`） |
| `NvDsSampleD2C_SRMsgGenerator` | `INvDsComponent` | 示範裝置到雲端通訊，產生可被上一個元件消費的 JSON 訊息 | `msg-tx`（`NvDsMsgRelayTransmitter`）、`msgconv-config`、`topic` |

## Smart record 訊息格式

`NvDsSampleC2DSmartRecordTrigger` 期待的 JSON 訊息欄位：

```cpp
{
    command: string,   // "start-recording" 或 "stop-recording"
    start: string,     // 例："2020-05-18T20:02:00.051Z"（ISO 8601）
    end: string,       // 例："2020-05-18T20:02:02.851Z"
    sensor: {
        id: string     // msgconv 設定檔中的感測器名稱
    }
}
```

相關：[[DS800-EXT-21-NvDsCloudMsg]]（訊息中繼與 broker）、[[DS800-EXT-32-NvDsSource]]（smart record／來源操作）。
