---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-audio
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-audio/deepstream_audio.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-audio 原始碼解析：採用apps-common設定檔驅動架構(AppCtx/NvDsPipeline/NvDsInstanceBin)，以SONYC ONNX模型做音訊分類，NvDsAudioFrameMeta轉NvDsEventMsgMeta。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - Audio
  - AppCommon
---

# deepstream-audio 原始碼解析

> 檔案：`deepstream_audio_main.c`（主程式入口，約 516 行）＋ `deepstream_audio.c`（管線建構，約 18KB）＋ `deepstream_audio.h`（約 148 行）＋ `deepstream_audio_config_parser.c`（設定檔解析，約 7KB）。這是本系列**第一支改用 `apps-common` 設定檔驅動架構**的範例，與 [[DS640-SRC-01-Test1]]~[[DS640-SRC-18-InferTensorMetaTest]] 直接在 `main()` 裡手刻 GStreamer 管線的寫法完全不同——執行時以 `-c <config-file>` 指定一份文字設定檔描述整個管線，程式只負責依設定檔動態組裝。

相關筆記：[[DS640-SRC-04-Test4]]、[[DS640-SRC-21-AvsyncApp]]

## 一、整體架構——與簡單範例的根本差異

```c
#include "deepstream_app_version.h"
#include "deepstream_common.h"
#include "deepstream_config.h"
#include "deepstream_perf.h"
#include "deepstream_audio_classifier.h"   // 對應 pgie 的音訊分類 bin
#include "deepstream_sinks.h"
#include "deepstream_sources.h"
#include "deepstream_streammux.h"
```
這些標頭檔屬於官方 `apps-common/includes`（`deepstream-app`、`deepstream-test5` 等「設定檔驅動」範例共用的基礎建設），每個 `NvDs*Bin` 結構都對應管線中的一段可重用子元件組，由 `create_pipeline()` 讀取 `NvDsConfig` 後動態 `gst_bin_add_many`／`gst_element_link_many` 組裝起來，而非寫死的拓樸。本篇只分析音訊範例特有的部分，共用架構不重複展開。

## 二、程式碼功能分類

### 1. `AppCtx`／`NvDsPipeline`／`NvDsInstanceBin`——三層管線狀態結構

```c
struct _AppCtx {
  bbox_generated_callback bbox_generated_post_analytics_cb;
  NvDsPipeline pipeline;
  NvDsConfig config;
  NvDsAppPerfStructInt perf_struct;
};
typedef struct {
  NvDsAudioClassifierBin audio_classifier_bin;
  NvDsSinkBin sink_bin;
} NvDsInstanceBin;
```
`AppCtx` 是整個應用程式的根狀態物件，`NvDsPipeline` 持有實際 `GstElement *pipeline`，`NvDsInstanceBin` 則是每路來源對應的一組「分類器＋sink」子管線實例。

### 2. `putenv("USE_NEW_NVSTREAMMUX=yes")`——強制新版 streammux

```c
/** deepstream-audio app would work only with the new streammux */
putenv("USE_NEW_NVSTREAMMUX=yes");
```
與前面多數範例用環境變數「可選」切換新舊 `nvstreammux` 不同，`deepstream-audio` **在程式碼內部寫死強制使用新版**，因為音訊批次處理（取樣率、聲道數對齊）只有新版 streammux 完整支援。

### 3. `bbox_generated_probe_after_analytics`——音訊分類結果轉事件訊息 Meta

```c
for (l_frame = batch_meta->frame_meta_list; ...) {
  NvDsAudioFrameMeta *frame_meta = l_frame->data;   // 注意：是 NvDsAudioFrameMeta
  NvDsEventMsgMeta *msg_meta = g_malloc0(sizeof(NvDsEventMsgMeta));
  generate_event_msg_meta(msg_meta, frame_meta->class_id, frame_meta);
  nvds_add_user_meta_to_audio_frame(frame_meta, user_event_meta);
}
```
這是全系列唯一使用 `NvDsAudioFrameMeta`（而非 `NvDsFrameMeta`）與 `nvds_add_user_meta_to_audio_frame()` 的範例——音訊 batch meta 走獨立的資料結構路徑，`class_label`/`class_id`/`confidence` 直接掛在 frame 層級。

### 4. RTCP Sender Report 時間戳處理（`playback_utc=FALSE` 模式）

`-p`（`playback-utc`）命令列參數決定事件的 UTC 時間戳來源，`FALSE` 時改用 RTSP 串流 RTCP Sender Report 回報的時間，並偵測時間戳是否發生「倒退」。

### 5. `generate_ts_rfc3339_from_ts`——手刻 RFC 3339 時間字串格式化

`GstClockTime`（奈秒精度）轉成 `NvDsEventMsgMeta.ts` 要求的 RFC 3339 字串格式，與 [[DS640-SRC-04-Test4]] 的事件訊息產生方式概念一致，只是資料來源從 `NvDsFrameMeta` 換成 `NvDsAudioFrameMeta`。

### 6. 四個事件 Meta 生命週期函式（copy/free 樣板）

`generate_event_msg_meta`（填值）、`meta_copy_func`（深拷貝）、`meta_free_func`（釋放）——與 [[DS640-SRC-04-Test4]] 的 `NvDsEventMsgMeta` copy/free 樣板完全相同，差異只在資料來源欄位。

## 三、與其他範例的關係

- 事件訊息 Meta 的 copy/free 樣板對照 [[DS640-SRC-04-Test4]]。
- 執行期鍵盤事件迴圈樣板同 [[DS640-SRC-21-AvsyncApp]]。

## 相關筆記

- [[DS640-SRC-04-Test4]]
- [[DS640-SRC-21-AvsyncApp]]
