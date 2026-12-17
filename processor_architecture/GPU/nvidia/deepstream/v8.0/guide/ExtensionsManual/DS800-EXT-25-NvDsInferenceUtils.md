---
title: "DeepStream 8.0 NvDsInferenceUtilsExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsInferenceUtilsExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 推論輔助元件：NvDsKittiDump、FPS／延遲量測、metadata 序列化與即時模型更新監看
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Inference
  - NVIDIA
---

DeepStream SDK 串流推論的輔助元件（多為 probe 回呼處理器與量測工具）。

## 元件

以下 `INvDsInPlaceDataHandler` 元件都有參數 `probe-connector`（`NvDsProbeConnector` handle），與 [[DS800-EXT-20-NvDsBase]] 的 `NvDsProbe` 搭配使用。

| 元件 | 說明 | 其他參數 |
|---|---|---|
| `NvDsKittiDump` | 把 frame 中的物件清單以修改過的 KITTI metadata 格式存成檔案 | `output-dir`：寫入目錄 |
| `NvDsFpsMeasurement` | 量測每個來源的 FPS | `enable`（True）、`interval`（印出間隔秒數，5）、`print-time`（同時印出時間，False） |
| `NvDsLatencyMeasurement` | 量測整體管線與各元件延遲；須設定環境變數 `NVDS_ENABLE_LATENCY_MEASUREMENT=1` | `enable`（True） |
| `NvDsAudioClassificationPrint` | 範例 probe，印出音訊分類標籤 | — |
| `NvDsPerClassObjectCounting` | 計算並印出目前 batch 中每個 class 的物件數 | `overlay-count`：是否把計數疊加在 frame 上（True） |
| `NvDsRoiClassificationResultParse` | 解析 ROI 的分類結果並附加為 OSD 文字 | — |
| `NvDsModelEngineWatchOTFTrigger`（`INvDsComponent`） | 監看模型 engine 檔，更新時觸發 `NvDsInferVideo` 的即時模型更新 | `nvdsinfervideo-prop-controller`（`NvDsInferVideoPropertyController`）、`watch-file`（監看的 engine 檔） |
| `NvDsMetaDeserialize`（`INvDsElement`） | 反序列化 DeepStream metadata 並附加到 buffer | `deserialize-lib`（使用的反序列化函式庫）、`video-in`／`video-out`（video／audio，ANY） |
| `NvDsMetaSerialize`（`INvDsElement`） | 序列化附在 buffer 上的 DeepStream metadata | `serialize-lib`、`video-in`／`video-out` |

即時模型更新搭配 [[DS800-EXT-24-NvDsInference]] 的 `NvDsInferVideo`。
