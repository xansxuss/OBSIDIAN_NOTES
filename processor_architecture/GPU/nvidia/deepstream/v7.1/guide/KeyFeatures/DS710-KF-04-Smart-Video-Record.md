---
title: DeepStream 7.1 Smart Video Record
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Smart_video.html
author: NVIDIA
published:
created: 2026-11-23
description: Smart Video Record 事件錄影：架構（編碼幀快取）、gst-nvdssr.h 完整 API/結構（已對照本機標頭校正）、test5 設定參數與預設值、雲端 JSON 觸發與限制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - SmartRecord
  - 錄影
---

# DeepStream 7.1 Smart Video Record

> 本篇已依 `/opt/nvidia/deepstream/deepstream-7.1/sources/includes/gst-nvdssr.h` 逐欄位核對校正。

## 一、架構

- 只錄**重要事件**相關片段，與推論管線平行運作
- 在 CPU 記憶體保留**已編碼幀快取**，錄影可包含事件**之前與之後**的畫面
- 錄影必須從 **I 幀**開始 → 快取前段非 I 幀會被丟棄，實際長度可能短於設定
- DS 6.0 起支援**音訊**：將產生編碼音訊位元流的元件接到 record bin 的 `asink` pad，音視訊 mux 到同一檔案

```
rtspsrc → depay → parse ─┬─→ decoder → 推論管線
                         └─→ [Smart Record bin（快取）] → 檔案
```

## 二、模組 API（`gst-nvdssr.h`）

```c
NvDsSRStatus NvDsSRCreate (NvDsSRContext **ctx, NvDsSRInitParams *params);
NvDsSRStatus NvDsSRStart  (NvDsSRContext *ctx, NvDsSRSessionId *sessionId,
                           guint startTime, guint duration, gpointer userData);
NvDsSRStatus NvDsSRStop   (NvDsSRContext *ctx, NvDsSRSessionId sessionId);
NvDsSRStatus NvDsSRDestroy(NvDsSRContext *ctx);
```

| API | 說明 |
|-----|------|
| `NvDsSRCreate` | 建立實例、回傳 context；在此設定預設時長；將 record bin（GstBin）加到 **parser 之後**；可註冊錄影結束 callback |
| `NvDsSRStart` | 將快取寫檔，回傳 session ID；`startTime` = 從現在往前幾秒（須小於 cache size）、`duration` = 開始後錄幾秒；總長 = `startTime + duration` |
| `NvDsSRStop` | 停止指定 session |
| `NvDsSRDestroy` | 釋放資源 |

### 回傳狀態（`NvDsSRStatus`）

```c
typedef enum {
  NVDSSR_STATUS_OK,
  NVDSSR_STATUS_INVALID_VAL,
  NVDSSR_STATUS_INVALID_OP,
  NVDSSR_STATUS_ERROR,
  NVDSSR_STATUS_CUSTOM1 = 100,
  NVDSSR_STATUS_CUSTOM2 = 101,
  NVDSSR_STATUS_CUSTOM3 = 102
} NvDsSRStatus;
```

### 初始化參數（`NvDsSRInitParams`，完整欄位）

```c
typedef struct NvDsSRInitParams
{
  NvDsSRCallbackFunc callback;    // 錄影完成時呼叫
  NvDsSRContainerType containerType; // NVDSSR_CONTAINER_MP4 / NVDSSR_CONTAINER_MKV
  guint width;                    // 選填，錄影輸出寬度，0 = 不轉碼
  guint height;                   // 選填，錄影輸出高度，0 = 不轉碼
  gchar *fileNamePrefix;          // 錄影檔名前綴
  gchar *dirpath;                 // 錄影輸出目錄
  guint defaultDuration;          // 預設錄影秒數
  union {
    guint videoCacheSize;         // 已棄用，改用 cacheSize
    guint cacheSize;              // 快取秒數，同時套用於影音
  };
} NvDsSRInitParams;
```

```c
NvDsSRInitParams params = {0};
params.containerType = NVDSSR_CONTAINER_MP4;
params.cacheSize = 30;                 // 秒
params.defaultDuration = 10;           // 秒
params.fileNamePrefix = "cam0";
params.dirpath = "/tmp/sr";
params.callback = sr_done_cb;          // 錄影結束 callback
NvDsSRCreate(&ctx, &params);
gst_bin_add(GST_BIN(pipeline), ctx->recordbin);
gst_element_link(h264parse, ctx->recordbin);

NvDsSRSessionId sid;
NvDsSRStart(ctx, &sid, 5 /*往前 5 秒*/, 10 /*再錄 10 秒*/, NULL);
```

### 實例 Context（`NvDsSRContext`，完整欄位）

```c
typedef struct NvDsSRContext
{
  GstElement *recordbin;    // 父 bin 元件（需手動加入 pipeline 並連接 parser）
  GstElement *recordQue;    // 快取用的 queue 元件
  GstElement *encodebin;    // 寫檔用的子 bin
  GstElement *filesink;     // 檔案輸出 sink
  gboolean gotKeyFrame;     // 是否已偵測到關鍵幀
  gboolean recordOn;        // 是否正在錄影
  gboolean resetDone;       // encodebin 是否已重置
  gboolean isPlaying;       // encodebin 是否在 PLAYING 狀態
  NvDsSRInitParams initParams;
  GMutex flowLock;          // 流程控制用的 mutex
  GThread *resetThread;     // 重置 encodebin 的執行緒
  gpointer uData;           // 使用者自訂資料指標
  gpointer privData;        // 內部私有資料指標
} NvDsSRContext;
```

### 錄影完成 Callback 與 `NvDsSRRecordingInfo`

```c
typedef gpointer (*NvDsSRCallbackFunc)(NvDsSRRecordingInfo *info, gpointer userData);

typedef struct NvDsSRRecordingInfo
{
  NvDsSRContext *ctx;              // SR bin context
  NvDsSRSessionId sessionId;       // 錄影 session ID
  gchar *filename;                 // 錄下的檔名
  gchar *dirpath;                  // 錄影輸出目錄
  guint64 duration;                // 錄影長度（毫秒）
  NvDsSRContainerType containerType;
  guint width;
  guint height;
  gboolean containsVideo;          // 是否含影像
  guint channels;                  // 錄下的音訊聲道數
  guint samplingRate;              // 錄下的音訊取樣率（Hz）
  gboolean containsAudio;          // 是否含音訊
} NvDsSRRecordingInfo;
```

callback 可直接從 `info->filename`、`info->duration` 等欄位取得剛完成的錄影檔資訊，不需自行追蹤檔名與時長。

## 三、deepstream-test5 設定（僅 RTSP 來源）

| 參數 | 說明 | 預設 |
|------|------|------|
| `smart-record` | 1 僅雲端訊息、2 雲端 + 本地事件 | — |
| `smart-rec-cache` | 快取秒數（越大越耗記憶體） | 30 |
| `smart-rec-duration` | 錄影秒數 | — |
| `smart-rec-start-time` | 從現在往前幾秒開始（< cache） | — |
| `smart-rec-default-duration` | 沒收到停止事件時自動停止 | 10 |
| `smart-rec-container` | 0 MP4、1 MKV | 0 |
| `smart-rec-interval` | 本地 start/stop 事件間隔（示範用） | 10 |
| `smart-rec-file-prefix` | 檔名前綴（每路不同） | `Smart_Record` |
| `smart-rec-dir-path` | 輸出目錄 | 目前目錄 |

## 四、雲端 JSON 訊息

```json
{
  "command": "start-recording",
  "start": "2020-05-18T20:02:00.051Z",
  "end": "2020-05-18T20:02:02.851Z",
  "sensor": { "id": "<sensor id>" }
}
```

- 範例僅支援 **Kafka** consumer（`[message-consumer0]`：`proto-lib`、`conn-str`、`config-file`、`subscribe-topic-list`、選填 `sensor-list-file`）

## 五、限制

- 不支援重疊錄影
- test5 只對 RTSP 來源啟用
- 雲端觸發範例只支援 Kafka
- 需從 I 幀開始，實際長度可能短於設定

## 相關筆記

- [[DS710-SA-04-test5]]
- [[DS710-PG-Gst-nvurisrcbin]] — `smart-rec-*` 屬性
- [[DS710-TS-02-FAQ]] — Smart Record FAQ
