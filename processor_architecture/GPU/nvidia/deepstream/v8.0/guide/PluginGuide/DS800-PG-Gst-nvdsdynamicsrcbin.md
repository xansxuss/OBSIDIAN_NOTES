---
title: DeepStream 8.0 Gst-nvdsdynamicsrcbin 插件（Developer Preview）
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsdynamicsrcbin.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvdsdynamicsrcbin(DS8.0新增，Developer Preview)：單一解碼器實例動態切換多路影片來源，不需重建管線，三個訊號與current-file/current-id屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvdsdynamicsrcbin
  - DeveloperPreview
---

# DeepStream 8.0 Gst-nvdsdynamicsrcbin 插件（Developer Preview）

> **DS 8.0 全新插件**。針對高解碼器吞吐量場景設計的自訂 GStreamer bin element。

## 一、功能概述

- 執行**動態來源管理**：多路影片串流之間無縫切換，**不需重建整條管線**
- 核心特色：**單一解碼器實例**服務多個來源（切換來源時重用同一個解碼器，而非每路各開一個）

| 方向 | 內容 |
|------|------|
| 輸入 | 影片檔案（GStreamer `parsebin` 支援的任意格式）、動態來源新增訊號（`add-source`） |
| 控制 | GObject 屬性 + 訊號 |

## 二、GObject 屬性

| 屬性 | 型別 | 存取 | 說明 | 預設 |
|------|------|------|------|------|
| `async-handling` | Boolean | 讀寫 | bin 是否自行處理非同步狀態切換 | false |
| `current-file` | String | 唯讀 | 目前處理中的檔案路徑 | NULL |
| `current-id` | — | 唯讀 | 目前來源 ID | — |
| GPU ID | Int | 讀寫 | 硬體解碼用 GPU | — |

## 三、三個動態來源管理訊號

官方頁面列出 nvdsdynamicsrcbin 支援 **3 個訊號**用於動態新增 / 切換 / 移除來源（確切訊號名稱頁面未完整列出，`add-source` 已確認；另有對應的移除 / 切換訊號，依設計推斷為 `remove-source` 類似配對），並透過**自訂 downstream 事件**（`GST_EVENT_CUSTOM_DOWNSTREAM`）通知應用程式來源已切換：

```c
/* 下游監聽自訂事件，偵測來源切換 */
if (GST_EVENT_TYPE(event) == GST_EVENT_CUSTOM_DOWNSTREAM) {
    const GstStructure *structure = gst_event_get_structure(event);
    /* 從 structure 讀取新來源資訊 */
}
```

## 四、基本管線範例

```c
GstElement *pipeline = gst_pipeline_new("dynamicsrcbin-test");
GstElement *src = gst_element_factory_make("nvdsdynamicsrcbin", "src");
GstElement *sink = gst_element_factory_make("fakesink", "sink");

gst_bin_add_many(GST_BIN(pipeline), src, sink, NULL);
gst_element_link(src, sink);

/* 切換來源後查詢目前狀態 */
gchar *current_file;
guint current_id;
g_object_get(G_OBJECT(src), "current-file", &current_file, NULL);
g_object_get(G_OBJECT(src), "current-id", &current_id, NULL);
```

移除舊來源時需手動把內部元件狀態設回 NULL 並從 bin 移除：

```c
gst_element_set_state(parsebin, GST_STATE_NULL);
gst_element_set_state(queue, GST_STATE_NULL);
gst_element_set_state(filesrc, GST_STATE_NULL);
gst_bin_remove(GST_BIN(dynamicsrcbin), filesrc);
gst_bin_remove(GST_BIN(dynamicsrcbin), queue);
gst_bin_remove(GST_BIN(dynamicsrcbin), parsebin);
```

## 五、定位與限制

- 標示為 **Developer Preview**，API 與行為未來版本可能變動
- 與 [[DS800-PG-Gst-nvmultiurisrcbin]] 的差異：nvmultiurisrcbin 是**每路各自獨立解碼**的多來源管理，nvdsdynamicsrcbin 則是**單一解碼器服務多路**，適合解碼器資源有限、來源需輪替播放的高吞吐情境

## 相關筆記

- [[DS800-PG-Gst-nvmultiurisrcbin]] — 多路獨立解碼 + REST API
- [[DS800-PG-Gst-nvurisrcbin]] — 單路 URI 來源 bin
