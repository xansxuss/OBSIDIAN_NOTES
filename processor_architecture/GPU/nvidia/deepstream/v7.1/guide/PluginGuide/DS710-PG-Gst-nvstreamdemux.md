---
title: DeepStream 7.1 Gst-nvstreamdemux 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvstreamdemux.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvstreamdemux 批次拆分插件：將批次幀拆回各路獨立 buffer（不複製影像），src_%u pad 與 per-stream-eos 行為。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvstreamdemux
  - demux
---

# DeepStream 7.1 Gst-nvstreamdemux 插件

> ⚠️ 7.1 官方頁面拒絕自動擷取（robots），本篇依 NVIDIA 通用版文件、7.1 SDK API 標頭與官方論壇回覆整理，屬性請以 `gst-inspect-1.0 nvstreamdemux` 實際輸出為準。

## 一、功能概述

- 將 nvstreammux 產生的**批次幀拆回個別 buffer**，每幀建立一個獨立 Gst Buffer
- **不複製影像資料**（零拷貝），只拆分 metadata 與 surface 參照
- 第 N 路來源（`pad_index = N`）從 `src_N` 輸出

```
nvstreammux ──► [推論 / 追蹤] ──► nvstreamdemux ─┬─ src_0 ─► 第 0 路輸出
                                                 ├─ src_1 ─► 第 1 路輸出
                                                 └─ src_N ─► ...
```

## 二、Pad

| Pad | 說明 |
|-----|------|
| `sink` | 接收批次 buffer |
| `src_%u` | Request pad，需以 `gst_element_request_pad_simple(demux, "src_%u")` 或 `src_0`、`src_1` 名稱索取 |

## 三、控制參數

| 屬性 | 說明 |
|------|------|
| `per-stream-eos` | 某來源收到 EOS 時**立即**對該路送出 EOS；預設要等**所有**串流都 EOS 才送 |

> 官方論壇說明：未設定 `per-stream-eos` 時，nvstreammux 每路的 stream-eos 訊息可能被 demux 在每個 src pad 轉發，bus 收到「來源數²」次 EOS 訊息；設為 true 即可每路只收到一次。

## 四、範例管線

```bash
gst-launch-1.0 -e \
  filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1280 height=720 \
  ! nvinfer config-file-path=config_infer_primary.txt \
  ! nvstreamdemux name=d \
  d.src_0 ! nvvideoconvert ! nvdsosd ! nveglglessink
```

C 程式索取 pad：

```c
GstPad *srcpad = gst_element_request_pad_simple(demux, "src_0");
GstPad *sinkpad = gst_element_get_static_pad(queue0, "sink");
gst_pad_link(srcpad, sinkpad);
gst_object_unref(srcpad);
gst_object_unref(sinkpad);
```

## 五、Stream EOS 訊息解析

DeepStream 插件以自訂 bus 訊息通知單一串流 EOS（`gst-nvmessage.h`）：

```c
if (gst_nvmessage_is_stream_eos(msg)) {
    guint stream_id;
    if (gst_nvmessage_parse_stream_eos(msg, &stream_id))
        g_print("串流 %u EOS\n", stream_id);
}
```

## 六、注意事項

- 與新版 streammux 搭配時（`USE_NEW_NVSTREAMMUX=yes`），使用 `gst-nvmultistream2` 內的新版 demux；論壇回報 DS 7.0 新版 demux 未處理 `GST_EVENT_EOS`（只處理 `GST_NVEVENT_STREAM_EOS`），如遇整條管線無法結束可留意
- 需要合併顯示時改用 [[DS710-PG-Gst-nvmultistreamtiler]]

## 相關筆記

- [[DS710-PG-Gst-nvstreammux]] / [[DS710-PG-Gst-nvstreammux-New]]
- [[DS800-PG-Gst-nvstreamdemux]] — DS 8.0 版本（可對照）
