---
title: DeepStream 7.1 Extensions Manual - NvDsSampleExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsSampleExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 範例擴充：template 插件設定提供者、事件訊息 meta 產生 probe、執行期增刪來源、C2D / D2C Smart Record 觸發範例元件。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Sample
---

# DeepStream 7.1 NvDsSampleExt

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.1 搜尋摘要與舊版同章節整理，部分參數可能不完整。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `44a711e4-8519-4a68-81e8-be7ee4af3ff0` |
| 版本 | 1.6.0 |

## 元件

| 元件 | 基底 | 說明 / 參數 |
|------|------|------------|
| `NvDsSampleVideoTemplateLib` | INvDsVideoTemplatePluginConfigComponent | 縮放影像；`scale-factor`（1.0） |
| `NvDsSampleAudioTemplateLib` | INvDsAudioTemplatePluginConfigComponent | 對音訊加雜訊；`noise-factor`（1.0） |
| `NvDsSampleProbeMessageMetaCreation` | INvDsInPlaceDataHandler | 產生 `NvDsEventMsgMeta` 送雲端（暫時實作，封裝 test5 的 `generate_event_msg_meta()`）；`car-color-unique-id`、`car-make-unique-id`、`vehicle-type-unique-id`、`generate-dummy-data`、`probe-connector` |
| `NvDsSampleSourceManipulator` | INvDsComponent | 週期增刪來源；`interval-sec`（10）、`max-num-sources`、`uri`、`source-manip-action` |
| `NvDsSampleC2DSmartRecordTrigger` | INvDsComponent | 收雲端 JSON 觸發 smart record；`msg-rx`、`smart-record-action`… |
| `NvDsSampleD2C_SRMsgGenerator` | INvDsComponent | 產生 smart record start/stop JSON 送雲端；`msg-tx`、`msgconv-config`、`topic`… |

## C2D Smart Record JSON

```json
{
  "command": "start-recording",
  "start": "2020-05-18T20:02:00.051Z",
  "end": "2020-05-18T20:02:02.851Z",
  "sensor": { "id": "<msgconv config 中的 sensor 名稱>" }
}
```

## 相關筆記

- [[DS710-GC-07-Developing-DS-Extensions]] — 這些元件的實作說明
- [[DS710-KF-04-Smart-Video-Record]]
