---
title: "DeepStream 8.0 常見問題(FAQ)"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_FAQ.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 官方FAQ頁，涵蓋安裝/效能/管線/RTSP/記憶體類型/Smart Record/Triton/NVTX除錯等常見問答
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Troubleshooting
tags:
  - DeepStream
  - FAQ
  - NVIDIA
  - GStreamer
---

> 本篇對應官方「DeepStream Troubleshooting and FAQ」分類下的第二篇文件「Frequently Asked Questions」，與 [[DS800-TS-01-Troubleshooting]] 同屬同一章節但各自獨立成頁。

## 一、一般性問題

- **解除安裝**：dGPU 移除 DeepStream 3.0 以前的舊版需手動清除 v4l2 plugin；DeepStream 4.0+ 版本於安裝目錄執行 `uninstall.sh`（需先設定 `PREV_DS_VER`）。Jetson 則直接重新刷機。
- **除錯模式執行**：`deepstream-app -c <config> --gst-debug=<debug#>`，除錯工具參考 [GStreamer Debugging Tools](https://gstreamer.freedesktop.org/documentation/tutorials/basic/debugging-tools.html)。
- **透過 SSH(PuTTY) + X11 轉發執行 deepstream-app 不會動作** — 圖形顯示相關限制，建議改用檔案輸出或 RTSP 輸出。
- **驗證 CUDA 安裝**：`nvcc --version`。

## 二、平台與功能支援

- **光流(Optical Flow)** 僅支援 Jetson AGX Orin、Jetson Orin NX，以及 Turing 架構 GPU（如 T4、RTX 2080）。
- **為何 DeepStream 4.0+ 必須使用 [[Gst-nvstreammux]]**：批次合成是後續 nvinfer 等元件運作的前提。
- **效能分析**：使用 NVIDIA Nsight Systems（系統層級效能分析工具）；GPU/記憶體使用率可用 `nvidia-smi`（dGPU）或 `tegrastats`（Jetson）。
- **1080p 串流記憶體使用量** 與 `nvstreammux` 在來源解析度不一致時的記憶體配置行為，詳見官方表格。

## 三、管線與設定範例

- 提供多種 `gst-launch-1.0` 範例管線：多路串流、單路串流、JPEG 解碼、dewarper、dsexample。
- Dewarper 相機校正參數可透過 OpenCV 計算，或由相機 EXIF 資料取得。
- `nvstreamdemux` 用於將批次輸出拆分回各別串流。
- 次要 GIE（Secondary GIE）裁切/縮放邏輯，以及如何從 `GstBuffer` 存出單張影格。

## 四、攝影機與 RTSP 串流

- **降低 RTSP 來源 FPS 抖動**：調整 buffer 大小、`latency`、重連間隔（reconnect interval）等參數。
- 10-bit / 12-bit 串流處理、NTP 時間戳記、丟幀、EOS 卡住等情境的排除方式。
- 攝影機幀率問題常可透過調整曝光設定修復。

## 五、記憶體類型與轉換

- Jetson 與 dGPU 支援的記憶體類型不同。
- 轉換規則、對齊需求，以及 Jetson 上最小 16x16 的對齊限制。

## 六、Smart Record

- 支援本機檔案與 RTSP 來源，但同一時間每個 source 僅能錄製一段。
- 預設錄影長度 10 秒、快取大小 30 秒；錄影中加入 bounding box 需額外客製。

## 七、Triton / nvinferserver

- Jetson 與 dGPU 上 Triton 支援方式不同，分類方法亦有差異。
- Batch size 需同時設定於應用設定檔與 Triton 的 `config.pbtxt`。
- 多 GPU / 多實例數量上限、Ensemble 模型、自訂運算（custom ops）支援情形。

## 八、疑難排解常見錯誤

常見的 GLib 錯誤、plugin 被 blacklist、static TLS 記憶體不足、EGL display 取得失敗、PTX 工具鏈問題、H.265 depay assertion 失敗等錯誤與對應解法，詳見官方頁面逐條列舉。

## 九、以 NVTX 進行效能剖析

說明如何在 Nsight Systems 中擷取並檢視各插件（per-plugin）的 NVTX 時間軸標記，用於定位管線中哪個環節耗時最多。

## 相關筆記

- [[DS800-TS-01-Troubleshooting]] — 疑難排解主文件（遷移/推論/Tracker/Triton/效能調校/雜項錯誤/Graph Composer）
- [[DS800-WSL-02-FAQ]] — WSL2 環境專屬 FAQ
