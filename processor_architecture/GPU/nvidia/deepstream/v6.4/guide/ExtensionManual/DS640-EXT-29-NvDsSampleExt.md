---
title: DeepStream 6.4 Extensions Manual - NvDsSampleExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsSampleExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 範例擴充：template插件設定提供者、事件訊息meta產生probe、執行期增刪來源、C2D/D2C Smart Record觸發範例元件。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Sample
---

# DeepStream 6.4 NvDsSampleExt

## 元件

| 元件 | 基底 | 說明 / 參數 |
|------|------|------------|
| `NvDsSampleVideoTemplateLib` | INvDsVideoTemplatePluginConfigComponent | 縮放影像；`scale-factor`（1.0） |
| `NvDsSampleAudioTemplateLib` | INvDsAudioTemplatePluginConfigComponent | 對音訊加雜訊；`noise-factor`（1.0） |
| `NvDsSampleProbeMessageMetaCreation` | INvDsInPlaceDataHandler | 產生 `NvDsEventMsgMeta` 送雲端（封裝 test5 的 `generate_event_msg_meta()`）；`car-color-unique-id`、`car-make-unique-id`、`vehicle-type-unique-id`、`generate-dummy-data`、`probe-connector` |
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

- [[DS640-GC-07-Developing-DS-Extensions]] — 這些元件的實作說明
- [[DS640-KF-01-Smart-Video-Record]]
