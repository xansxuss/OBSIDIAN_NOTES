---
title: DeepStream 7.1 NTP Timestamp in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_NTP_Timestamp.html
author: NVIDIA
published:
created: 2026-11-23
description: 每幀 NTP 時間戳記兩種來源（主機系統時間 / RTSP RTCP Sender Report）的設定方式與用 tshark 驗證 SR。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - NTP
  - RTSP
  - RTCP
---

# DeepStream 7.1 NTP Timestamp

DS 5.0 起可為每幀設定 NTP 時間戳記，存在 `NvDsFrameMeta.ntp_timestamp`。

## 一、兩種方法

| | 方法 1：主機系統時間 | 方法 2：RTSP 來源 NTP |
|-|---------------------|---------------------|
| 時間點 | 幀進入 nvstreammux 時 | 依攝影機 RTCP SR 換算的擷取時間 |
| 前提 | **主機同步 NTP** | RTSP 來源**有送 RTCP Sender Report** |
| nvstreammux | `attach-sys-ts=TRUE` | `attach-sys-ts=FALSE` |
| deepstream-app | `[streammux] attach-sys-ts-as-ntp=1` | `[streammux] attach-sys-ts-as-ntp=0` |
| 額外 | — | 建立 `rtspsrc` / `uridecodebin` 後呼叫 `configure_source_for_ntp_sync()` |

方法 2 參考 `deepstream_source_bin.c` 的 `create_rtsp_src_bin()`：

```c
GstElement *src = gst_element_factory_make("rtspsrc", "src");
g_object_set(src, "location", uri, NULL);
configure_source_for_ntp_sync(src);   // 解析 SR 並計算每幀 NTP
```

## 二、驗證攝影機是否送 SR

```bash
sudo apt-get install tshark
sudo tshark -D                                                  # 找介面
sudo tshark -i <interface> -f "src host <camera IP>" -Y "rtcp"  # 先開始監聽
gst-launch-1.0 rtspsrc location=<RTSP URL> ! fakesink           # 再拉流
```

輸出出現 **「Sender Report   Source description」** 即表示有送 SR。

> 若 NTP 為 0：RTCP SR 沒帶 NTP 資料（見 [[DS710-TS-02-FAQ]] #33）。新版 streammux 另有 `frame-duration` 屬性做幀率修正（見 [[DS710-PG-Gst-nvstreammux-New]]）。

## 相關筆記

- [[DS710-PG-Gst-nvstreammux]] — `attach-sys-ts`
