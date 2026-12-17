---
title: DeepStream 6.4 插件指南 - Gst-nvdsudpsink
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsudpsink.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsudpsink基於Rivermax SDK的UDP/RTP傳送端插件，支援SMPTE 2110等專業廣播級網路傳輸，需Mellanox ConnectX網卡。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsudpsink
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsudpsink

## 功能概述

`Gst-nvdsudpsink` 是管線末端的 **sink 元件**，負責把資料**打包成 RTP 封包並透過網路送出**，同樣基於 **NVIDIA Rivermax SDK**。本插件**僅能搭配 NVIDIA Mellanox ConnectX-5 以上網卡**使用，且需安裝 Rivermax SDK 及其授權。系統上同時存在 GStreamer 開源內建的 `udpsink` 作為一般用途的替代方案。

> 使用前置需求：同 [[DS640-PG-Gst-nvdsudpsrc]]，應用程式需要 `CAP_NET_RAW` 權限（superuser 執行或 `setcap`）。

## 三種運作模式

| 模式 | 啟用方式 | 說明 |
|---|---|---|
| **RTP packets with Rivermax Generic API**（預設） | 不須額外設定 | 插件不關心 RTP payload 實際內容，直接依標準 Rivermax Generic API 傳送封包 |
| **RTP packets with Rivermax Media API** | 設定 `sdp-file` 屬性 | 支援 SMPTE 2110-20（未壓縮視訊）、SMPTE 2110-30（未壓縮音訊）並做流量塑形（traffic shaping）；未壓縮視訊還需同時設定 `packets-per-line`、`payload-size` |
| **Uncompressed 模式** | `sdp-file` + 輸入為未壓縮影音畫面 | 輸入不是 RTP 封包而是直接的未壓縮視訊/音訊畫面 |

## 主要控制參數

| 屬性 | 說明 |
|---|---|
| `port` / `host` | 傳送目標的連接埠/位址 |
| `sdp-file` | SDP（Session Description Protocol）描述檔路徑 |
| `packets-per-line` / `payload-size` | 未壓縮視訊模式下，每行像素對應的封包數與 payload 大小（依格式查表，如 RGB 1920x1080 10bit：payload-size=1220, packets-per-line=6，詳見 SMPTE ST 2110-20:2017） |
| `ptp-src` | 設定後改用 Rivermax 硬體時鐘（PTP來源，網卡提供）產生 RTP 時間戳，而非系統時鐘 |
| `gpu-id` | GPU Direct 功能（僅 SMPTE 2110-20 的 Mode 3 支援）所需設定的 GPU 裝置 |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 支援 Rivermax Generic 與 Media API | | — |
| 支援硬體時鐘（PTP）做 RTP 時間戳 | 除系統時鐘外，可改用網卡的PTP硬體時鐘來源 | DS 6.2 |
| 支援渲染執行緒親和性 | 獨立執行緒負責打包與傳送，可綁定特定CPU核心 | DS 6.x |

## 相關筆記

- [[DS640-PG-Gst-nvdsudpsrc]] — 對應的網路接收端插件
