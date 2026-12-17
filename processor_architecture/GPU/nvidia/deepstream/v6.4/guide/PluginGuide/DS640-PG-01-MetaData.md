---
title: DeepStream 6.4 插件指南 - MetaData in the DeepStream SDK
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_metadata.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream metadata核心結構NvDsBatchMeta/NvDsFrameMeta/NvDsObjectMeta/NvDsClassifierMeta階層關係與自訂metadata機制。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - Metadata
  - nvidia
---

# DeepStream 6.4 插件指南 - MetaData in the DeepStream SDK

## 基本概念

GStreamer 中資料傳輸的基本單位是 **Gst Buffer**，每個 Gst Buffer 都附帶其 metadata。DeepStream SDK 在此基礎上附加了自己的 metadata 物件 **`NvDsBatchMeta`**。這個批次層級的 metadata 是在 **`Gst-nvstreammux`** 插件中建立的——即多路輸入串流被批次化（batching）的那個階段，之後下游所有插件（推論、追蹤、OSD…）都基於這個結構讀取/寫入資訊。附加方式是將 `NvDsBatchMeta` 結構掛上 Gst Buffer，並將 `GstNvDsMetaType.meta_type` 設為 `NVDS_BATCH_GST_META`（宣告於 `sources/include/gstnvdsmeta.h`）。

## 核心結構階層

```
NvDsBatchMeta（整批次）
 └─ NvDsFrameMeta（批次中的單一畫面）
     └─ NvDsObjectMeta（畫面中的單一偵測物件）
         ├─ NvDsClassifierMeta（分類器輸出，如次級分類結果）
         │    └─ NvDsLabelInfo（分類標籤資訊）
         └─ parent（指向父物件的指標，用於二級分類/串接推論場景）
```

- **`NvDsObjectMeta`** 重要欄位：`class_id`（類別ID）、`object_id`（追蹤ID，由 nvtracker 填入）、`confidence`（偵測信心值）、`tracker_confidence`（追蹤信心值）、`obj_label`（物件標籤字串）、`parent`（父物件指標）。
- **`NvDsClassifierMeta`**：`num_labels`（標籤數量）、`classifier_type`（分類器類型字串）。

## 新增/操作 Metadata 的核心 API

| 函式 | 用途 |
|---|---|
| `nvds_create_batch_meta()` / `nvds_destroy_batch_meta()` | 建立/銷毀整個批次 metadata |
| `nvds_add_frame_meta_to_batch()` / `nvds_remove_frame_meta_from_batch()` | 新增/移除畫面層級 metadata |
| `nvds_add_obj_meta_to_frame()` | 新增物件 metadata 到指定畫面（可指定 `obj_parent` 建立父子關係） |
| `nvds_add_classifier_meta_to_object()` / `nvds_remove_classifier_meta_from_obj()` | 新增/移除分類器 metadata |
| `nvds_acquire_obj_meta_from_pool()` | 從記憶體池取得物件 metadata（避免頻繁配置/釋放記憶體） |
| `nvds_copy_frame_meta()` / `nvds_copy_obj_meta()` / `nvds_copy_classifier_meta()` | 深層複製各層級 metadata |

## 自訂 Metadata 機制

DeepStream 也提供在 **批次、畫面、或物件層級**新增應用程式自訂 metadata 的機制（`NvDsUserMeta`），讓開發者能附加 SDK 標準結構未涵蓋的額外資訊（例如客製化演算法的中間結果）。若要在 `Gst-nvstreammux` **之前**的插件就附加 metadata，需要特別處理，因為此時 `NvDsBatchMeta` 尚未建立。範例程式 `deepstream-user-metadata-test`（`sources/apps/sample_apps/`）示範了完整的自訂 metadata 使用方式。

## 相關筆記

- [[DS640-PG-00-Plugin-Overview]] — 插件指南總覽
- [[DS640-PG-Gst-nvstreammux]] — NvDsBatchMeta 的建立來源
- [[DS640-PG-Gst-nvinfer]] — NvDsObjectMeta/NvDsClassifierMeta 的主要填入者
- [[DS640-PG-Gst-nvtracker]] — object_id/tracker_confidence 的填入者
- [[project-556-ai-alert]]、[[multi-stream-inference]] — 使用者自己的推論/告警專案，若未來改用DeepStream重構，這套metadata階層是理解管線資料流的起點
