---
title: DeepStream 6.4 插件指南 - Gst-nvdsudpsrc
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsudpsrc.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsudpsrc基於Rivermax SDK的UDP/RTP來源插件，用於專業廣播(SMPTE 2110)級低延遲網路影音接收。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsudpsrc
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsudpsrc

## 功能概述

`Gst-nvdsudpsrc` 是一個**來源（source）型元件**，用於從網路**接收 UDP-RTP 封包**。內部透過 **NVIDIA Rivermax SDK** 的 API 做網路通訊——Rivermax 是專為低延遲、高吞吐量的專業媒體（廣播級）網路應用設計的 SDK，常見於 SMPTE 2110 等未壓縮影音網路傳輸標準。相較於 GStreamer 開源內建的 `udpsrc`，本插件提供更貼近廣播業界標準的特性。

> 使用前置需求：應用程式（或 `gst-launch-1.0`）需要 **`CAP_NET_RAW`** 權限，可用 superuser 執行，或執行 `sudo setcap CAP_NET_RAW=ep <應用程式路徑>` 設定。

## 輸入與輸出

- **輸入**：無（從網路接收）
- **輸出**：依模式而定，可為 `GstBufferList`（RTP 封包內容）、或直接解封裝後的未壓縮影音畫面

## 主要特性

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 標頭與 payload 分離 | RTP 標頭與 payload 可分配到不同記憶體 | DS 6.0 |
| 支援任意類型 RTP 封包 | 固定標頭/payload大小的RTP封包可直接去封包組成畫面 | DS 6.3 |
| RTP payload 直接位於 GPU 記憶體 | 避免 GPU 處理時的額外複製 | DS 6.0 |

## 主要控制參數

| 屬性 | 說明 |
|---|---|
| `local-iface-ip`（或環境變數 `LOCAL_IFACE_IP`） | 本機網卡介面 IP |
| `address` / `port` | 接收位址與連接埠 |
| `uri` | 伺服器位址，格式 `udp://<ip>:<port>` |
| `source-address` | 單播（unicast）來源位址過濾，只接收指定發送端資料 |
| `payload-size` / `header-size` | RTP 封包的 payload/標頭大小 |
| `num-packets` | 封包數量相關設定 |

## 相關筆記

- [[DS640-PG-Gst-nvdsudpsink]] — 對應的網路傳送端插件
