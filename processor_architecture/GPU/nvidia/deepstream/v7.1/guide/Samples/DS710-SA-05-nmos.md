---
title: DeepStream 7.1 Reference Application - deepstream-nmos app
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_ref_app_nmos.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-nmos：以 NvDsNmos 函式庫讓 DeepStream 成為 NMOS 節點，收發 SMPTE ST 2110-20/30，三種運作模式與 Easy-NMOS 測試。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - NMOS
  - ST2110
---

# DeepStream 7.1 Reference Application - deepstream-nmos app

## 一、架構

- 使用 **NvDsNmos** 函式庫（`libs/nvdsnmos`）建立、銷毀、管理 NMOS 節點
- 節點以 **AMWA IS-04 Registration API** 自動探索並註冊到網路上的 NMOS Registry
- 依 NMOS Controller 的 **AMWA IS-05 Connection API** 請求重新設定影音管線
- 收發透過 [[DS710-PG-Gst-nvdsudpsrc]] / [[DS710-PG-Gst-nvdsudpsink]]（Rivermax）

## 二、三種模式

| 模式 | 說明 |
|------|------|
| NMOS Receiver（預設） | 提供 Receiver 設定 UDP 來源接收 ST 2110-20/-30；影像做物件偵測 + BBox 後渲染，音訊直接播放 |
| NMOS Sender | 提供 Sender 設定 UDP sink 送出 ST 2110-20/-30（來源為 videotestsrc / audiotestsrc） |
| Receiver + Sender | 接收 → 處理 → 再由 UDP sink 送出 |

## 三、Easy-NMOS 測試環境

使用 `github.com/rhastie/easy-nmos` 以 docker-compose 架設 Registry + Controller：
1. 依專案說明修改 docker-compose 的網路設定（IP）
2. 啟動後以瀏覽器開啟 Controller 頁面，連接 DeepStream 節點的 Sender / Receiver

## 四、參考管線（nvdsnmosbin）

```bash
gst-launch-1.0 nvdsnmosbin name=nmos hostname=passthrough.local \
  src_1::sdp=file:///sdps/video \
  src_1::nvdsudpsrc-desc="nvdsudpsrc header-size=20 payload-size=1200 gpu-id=0" \
  sink_1::sdp=file:///sdps/video \
  sink_1::nvdsudpsink-desc="nvdsudpsink payload-size=1220 packets-per-line=4" \
  nmos.src_1 ! "video/x-raw(memory:NVMM),format=UYVP,width=1920,height=1080,framerate=60/1" \
  ! nvvideoconvert ! ... ! nmos.sink_1
```

> 此管線引自 NVIDIA Holoscan for Media 文件的 DeepStream 範例。

## 相關筆記

- [[DS710-PG-Gst-nvdsudpsrc]] / [[DS710-PG-Gst-nvdsudpsink]]
- [[DS710-SA-01-C-Sample-Apps]]
