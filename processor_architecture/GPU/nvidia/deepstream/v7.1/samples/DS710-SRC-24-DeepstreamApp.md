---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-app（參考應用）
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-app/deepstream_app.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-app（官方參考應用）原始碼解析：apps-common元件總覽、多組設定檔同時執行、Tiled Display互動式單路放大(z/c按鍵+row/col選取)、定時pipeline重建
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - ReferenceApplication
  - AppCommon
  - TiledDisplay
---

# deepstream-app 原始碼解析（官方參考應用）

> 檔案：`deepstream_app.c`（約 75KB，全系列最大單檔，管線建構核心）＋ `deepstream_app_main.c`（約 26KB，CLI/互動控制）＋ `deepstream_app_config_parser.c`（約 31KB，純文字 `.txt` 設定檔解析）＋ `deepstream_app_config_parser_yaml.cpp`（YAML 設定檔解析）＋ `deepstream_app.h`（約 8KB，完整狀態結構）。這是 DeepStream SDK 的**官方參考應用程式**，整合了幾乎所有 `apps-common` 元件（PGIE/SGIE/Tracker/PreProcess/SecondaryPreProcess/OSD/SegVisual/DsAnalytics/DsExample/Tiled Display/C2D 訊息/Image Save），單一執行檔即可透過設定檔組出從單路到多路、從純推論到串流告警的完整應用，是後續所有「設定檔驅動」範例（[[DS710-SRC-20-AudioApp]]、[[DS710-SRC-25-Test5]] 等）的架構藍本。

## 一、`NvDsInstanceBin`——元件目錄最完整的一份

```c
typedef struct {
  GstElement *bin, *tee, *msg_conv;
  NvDsPreProcessBin preprocess_bin;
  NvDsPrimaryGieBin primary_gie_bin;
  NvDsOSDBin osd_bin;
  NvDsSegVisualBin segvisual_bin;
  NvDsSecondaryGieBin secondary_gie_bin;
  NvDsSecondaryPreProcessBin secondary_preprocess_bin;
  NvDsTrackerBin tracker_bin;
  NvDsSinkBin sink_bin;
  NvDsSinkBin demux_sink_bin;
  NvDsDsAnalyticsBin dsanalytics_bin;
  NvDsDsExampleBin dsexample_bin;
} NvDsInstanceBin;
```
相較於 [[DS710-SRC-20-AudioApp]] 只有「分類器＋sink」兩個子 bin，`deepstream-app` 的 `NvDsInstanceBin` 涵蓋了完整的推論/追蹤/分析鏈：預處理（`preprocess_bin`，對應 [[DS710-SRC-17-PreprocessTest]]）→ 主推論（`primary_gie_bin`）→ 追蹤（`tracker_bin`）→ 二次預處理＋二次推論（`secondary_preprocess_bin`/`secondary_gie_bin`，分類器串聯）→ 分析規則（`dsanalytics_bin`，對應 [[DS710-SRC-16-NvdsanalyticsTest]]）→ OSD 疊字（`osd_bin`）→ 分割視覺化（`segvisual_bin`）→ 自訂範例處理（`dsexample_bin`，對應 [[DS710-SRC-13-OpencvTest]]）→ sink。`NvDsPipeline` 另外還有 `demux_instance_bins[MAX_SOURCE_BINS]`（demux 模式：每路各自獨立輸出，不經 tiler 合併，對比 `instance_bins[]` 的 tiler 合併模式）。

## 二、程式碼功能分類

### 1. 多組設定檔同時執行（`appCtx[]` 陣列 + `num_instances`）

```c
AppCtx *appCtx[MAX_INSTANCES];
guint num_instances;
...
for (i = 0; i < num_instances; i++) {
  if (!appCtx[i]->quit) break;
}
```
`deepstream-app` 支援命令列傳入多個 `-c config1.txt -c config2.txt ...`，每個設定檔對應一個完全獨立的 `AppCtx`（各自的 pipeline、GPU 配置等），`event_thread_func` 以全域索引 `rcfg`（runtime config 選擇，透過 `c` 鍵切換）決定目前鍵盤操作要作用在哪一組 `appCtx` 上——這是唯一支援「同一個行程內跑多條完全獨立管線」的範例。

### 2. Tiled Display 互動式單路放大（`z`/`c` 按鍵 + row/col 選取狀態機）

```c
case 'z':
  if (tiled_display_config.enable && source_id == -1 && selecting == FALSE) {
    selecting = TRUE;                       // 進入「選取列/欄」模式
  } else {
    g_object_set (G_OBJECT (tiler), "show-source", -1, NULL);   // 回到全部平鋪
  }
  break;
...
if (selecting) {
  if (rrowsel == FALSE) {                   // 第一次按數字鍵 → 選 row
    rrow = c - '0'; rrowsel = TRUE;
  } else {                                  // 第二次按數字鍵 → 選 column，算出 source_id
    source_id = tile_num_columns * rrow + rcol;
    g_object_set (G_OBJECT (tiler), "show-source", source_id, NULL);
  }
}
```
這是 `nvmultistreamtiler`（[[DS800-EXT-39-NvDsVisualization]] 的 `NvDsTiler`）`show-source` 屬性的互動控制範例：按 `z` 進入「列欄選取」狀態機，依序輸入兩位數字（列號、欄號）換算成 `source_id = columns * row + col`，設給 `show-source` 屬性即可讓 tiler 從「全部平鋪」切到「單路全螢幕放大」；README/執行期提示也支援滑鼠左鍵點擊指定路放大、右鍵回到平鋪（滑鼠互動邏輯在 `deepstream_app.c` 內以 OSD 疊加層的事件 probe 實作，未在本篇展開）。

### 3. 定時管線重建（`pipeline_recreate_sec`）

```c
if (appCtx[i]->config.pipeline_recreate_sec)
  g_timeout_add_seconds (appCtx[i]->config.pipeline_recreate_sec, recreate_pipeline_thread_func, appCtx[i]);
```
設定檔可指定「每隔 N 秒自動銷毀並重建整條管線」，用於長時間無人值守運行時定期釋放資源、重新整理連線狀態（RTSP 重連等），是生產環境穩定性設計的典型手法，其他範例均未提供此機制。

### 4. `NvDsConfig` 涵蓋範圍——所有子系統設定的總表

`deepstream_app.h` 的 `NvDsConfig` 結構羅列了 `streammux_config`／`osd_config`／`segvisual_config`／`preprocess_config`／`secondary_preprocess_sub_bin_config[]`／`primary_gie_config`／`tracker_config`／`secondary_gie_sub_bin_config[]`／`sink_bin_sub_bin_config[]`／`message_consumer_config[]`（C2D 雲端下行訊息消費者）／`tiled_display_config`／`dsanalytics_config`／`dsexample_config`／`msg_conv_config`／`image_save_config`，以及 `use_nvmultiurisrcbin`／`http_ip`／`http_port`（透過 REST API 動態增減串流來源，對應 DeepStream 的 `nvmultiurisrcbin` + REST Server 機制）、`global_gpu_id`（一次性為所有未個別指定 `gpu_id` 的元件設定全域 GPU）。這張設定表基本上是 DeepStream apps-common 所有可配置子系統的完整清單，後續精簡範例（test5、audio 等）的 `NvDsConfig` 都是這份清單的子集。

### 5. `extract_sei_type5_data`／`sei_uuid`——H.264/H.265 SEI 使用者資料提取

設定欄位 `extract_sei_type5_data`＋`sei_uuid` 用於從視訊編碼串流的 SEI（Supplemental Enhancement Information）NAL 單元中提取使用者自訂的 Type 5（user-data-unregistered）資料——常見於監視器/編碼器端嵌入時間戳、GPS 座標等中介資料，由指定的 UUID 篩選出屬於自己應用的 SEI payload，是其餘範例未涉及的進階串流中介資料處理功能。

## 三、與其他範例的關係

- apps-common 元件總覽對照：預處理 [[DS710-SRC-17-PreprocessTest]]；分析規則 [[DS710-SRC-16-NvdsanalyticsTest]]；OpenCV 自訂處理 [[DS710-SRC-13-OpencvTest]]。
- Tiler／`show-source` 元件規格見 [[DS800-EXT-39-NvDsVisualization]]。
- 設定檔驅動架構的精簡版見 [[DS710-SRC-20-AudioApp]]、[[DS710-SRC-25-Test5]]。

## 相關筆記

- [[DS710-SRC-20-AudioApp]]
- [[DS710-SRC-17-PreprocessTest]]
- [[DS710-SRC-16-NvdsanalyticsTest]]
- [[DS800-EXT-39-NvDsVisualization]]
