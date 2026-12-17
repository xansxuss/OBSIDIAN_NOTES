---
title: "DeepStream 8.0 Samples — Python 範例程式總覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Python_Sample_Apps.html
author:
published:
created: 2026-11-20
description: DeepStream 8.0 Python 範例程式列表，涵蓋基礎推論、影像存取、光流、分割、動態串流等
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 範例程式
  - Python
  - GStreamer
---

## 概述

Python 範例程式以獨立套件形式發布，位於 GitHub：  
[NVIDIA-AI-IOT/deepstream_python_apps](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps)

**DS 8.0 環境需求**：Ubuntu 24.04、Python 3.12、Gst Python v1.24.1

> Jetson 上若缺少 Gst Python，請依 bindings readme 安裝。

---

## 範例程式清單

| 範例 | 路徑 | 說明 |
|------|------|------|
| Simple test 1 | `apps/deepstream-test1` | 單路 H.264 串流推論與 OSD 顯示 |
| Simple test 2 | `apps/deepstream-test2` | test1 + 追蹤器 + 二次分類器 |
| Simple test 3 | `apps/deepstream-test3` | 多路輸入（uridecodebin）+ 批次合成 + metadata 擷取 |
| Simple test 4 | `apps/deepstream-test4` | 訊息轉換 + Broker 插件 + 事件 metadata + custom copy/free 函式 |
| USB camera | `apps/deepstream-test1-usbcam` | test1 修改版，使用 USB 攝影機單路輸入 |
| RTSP output | `apps/deepstream-test1-rtsp-out` | test1 修改版，將視覺化結果以 RTSP 串流輸出 |
| Image data access | `apps/deepstream-imagedata-multistream` | 以 NumPy array 存取影像幀，信心度篩選，幀修改，OpenCV 儲存 |
| Optical flow | `apps/deepstream-opticalflow` | 光流 metadata 轉為 NumPy array，以 OpenCV 視覺化 |
| Segmentation | `apps/deepstream-segmentation` | 語意分割 metadata 轉 NumPy，以 OpenCV 視覺化 |
| Analytics | `apps/deepstream-nvdsanalytics` | 使用 nvdsanalytics 插件讀取批次分析 metadata |
| Runtime source add/delete | `apps/runtime_source_add_delete` | 管線執行中動態新增/移除輸入來源 |
| Face redaction | `apps/deepstream-imagedata-multistream-redaction` | 存取影像幀 → 臉部偵測 → 馬賽克遮蔽 |
| RTSP in/out | `apps/deepstream-rtsp-in-rtsp-out` | 多路 RTSP 輸入 + RTSP 輸出 |
| Preprocess test | `apps/deepstream-preprocess-test` | 以 nvdspreprocess 對 ROI 進行自訂前處理 |
| Demuxer | `apps/deepstream-demux-multi-in-multi-out` | test3 擴展版，以 nvstreamdemux 拆分批次輸出 |
| CuPy | `apps/deepstream-imagedata-multistream-cupy` | GPU 緩衝區以 CuPy array 存取，直接在 GPU 修改影像 |
| Segmask | `apps/deepstream-segmask` | 從 metadata 擷取遮罩參數，並進行縮放/二值化 |
| Custom binding | `apps/deepstream-custom-binding-test` | 透過 NvDsUserMeta 附加並擷取自訂 Python 資料結構 |

---

## 相關筆記

- [[DS800-SA-01-C-Sample-Apps]] — C/C++ 範例程式總覽
- [[DS800-PG-Gst-nvdspreprocess]] — 自訂前處理插件
- [[DS800-PG-Gst-nvstreamdemux]] — 批次解多工插件
