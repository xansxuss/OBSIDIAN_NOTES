---
title: DeepStream 6.4 插件指南 - Gst-nvdsanalytics
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsanalytics.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsanalytics插件(ROI篩選/過度擁擠偵測/方向偵測/越線偵測)，依賴nvinfer+nvtracker metadata。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsanalytics
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsanalytics

## 功能概述

`Gst-nvdsanalytics` 針對 [[DS640-PG-Gst-nvinfer]]（主偵測器）與 [[DS640-PG-Gst-nvtracker]] 附加的 metadata 執行**分析運算**，提供四種分析功能，**以批次模式運作，每個來源串流各自維護獨立的上下文狀態**：

| 分析功能 | 說明 | 依賴 |
|---|---|---|
| **ROI Filtering**（ROI 篩選） | 只保留落在指定感興趣區域（ROI）內的物件偵測結果 | 僅需主偵測器輸出 |
| **Overcrowding Detection**（過度擁擠偵測） | 當指定 ROI 內的物件數超過門檻值時觸發 | 僅需主偵測器輸出 |
| **Direction Detection**（方向偵測） | 依物件歷史位置與目前畫面資訊，判斷其移動是否符合預先設定的方向；結果附加於每個物件的 metadata | **需要 tracker-id**（物件歷史軌跡） |
| **Line Crossing**（越線偵測） | 偵測物件是否跨越指定虛擬線；結果附加於物件 metadata，並於畫面 metadata 累加該線的累計計數與單幀計數 | **需要 tracker-id** |

> 因方向偵測與越線偵測皆需要物件的歷史軌跡/狀態，**管線中必須先接 nvtracker 才能使用這兩項功能**；ROI 篩選與過度擁擠偵測僅需主偵測器輸出即可運作。

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `config-file` | 分析規則設定檔路徑，範例位於 `sources/apps/sample_apps/deepstream-nvdsanalytics-test/config_nvdsanalytics.txt` |

## 設定檔重點群組

- **`[roi-filtering-stream-<n>]`**：定義某串流的 ROI 篩選規則（含 `roi-RF`、適用的 `class-id`）
- **`[overcrowding-stream-<n>]`**：過度擁擠參數，`roi-OC`（ROI座標）、`object-threshold`（觸發門檻物件數）
- **`[direction-detection-stream-<n>]`**：`direction-<label>=x1;y1;x2;y2`（方向向量兩端點座標）
- **`[line-crossing-stream-<n>]`**：`line-crossing-<label>=` 多個座標點定義虛擬線；`mode`（`loose`/`balanced`/`strict`，方向判定嚴格程度遞增）、`extended`（是否將線視為無限延伸）

## 典型管線片段

```
nvinfer config-file-path=nvdsanalytics_pgie_config.txt ! \
nvtracker ll-lib-file=libnvds_nvmultiobjecttracker.so ll-config-file=config_tracker_NvDCF_perf.yml ! \
nvdsanalytics config-file=config_nvdsanalytics.txt ! nvvideoconvert ! nvdsosd ! ...
```

> 注意：要在畫面上看到方向/越線標籤，`nvdsosd` 必須接在 `nvdsanalytics` 之後。

## 相關筆記

- [[DS640-PG-Gst-nvtracker]] — Direction Detection 與 Line Crossing 的前提依賴
- [[DS640-PG-Gst-nvinfer]] — ROI Filtering/Overcrowding 的資料來源
- [[project-556-ai-alert]] — 使用者海洋廢棄物/油污偵測告警系統，若需要「進入特定海域/航道才告警」或「越界計數」等規則，nvdsanalytics 的 ROI/越線功能可直接對應需求
