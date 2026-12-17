---
title: DeepStream 6.4 官方文件 - Networked Media Open Specifications (NMOS) in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_library_nvdsnmos.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvDsNmos函式庫，AMWA IS-04/IS-05規範，SMPTE ST 2110非壓縮影音流的Sender/Receiver動態管理。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - NMOS
  - nvidia
---

# DeepStream 6.4 官方文件 - Networked Media Open Specifications (NMOS) in DeepStream

## 功能概述

**NvDsNmos** 是一套工具函式庫，提供 API 讓 DeepStream 應用程式建立、銷毀、並內部管理一個 **NMOS Node（節點）**。NvDsNmos 目前支援**非壓縮影像與音訊**的 Sender（發送端）與 Receiver（接收端），即 **SMPTE ST 2110-20**（視訊）與 **SMPTE ST 2110-30**（音訊）串流。

## 支援規範

NvDsNmos 以 **Sony nmos-cpp** 開源實作為基礎，支援：
- **AMWA IS-04**（NMOS Discovery and Registration Specification，v1.3）— 讓 NMOS Node 能**自動探索**並**註冊**到網路上的 NMOS Registry
- **AMWA IS-05**（NMOS Device Connection Management Specification）— 處理 Connection API 請求

## 運作方式

函式庫提供**回呼函式（callback）**處理來自 **NMOS Controller** 的 AMWA IS-05 Connection API 請求，這些回呼可用來**動態更新**正在運行的 DeepStream 管線的傳輸參數（如 transport 設定）。此特性讓 DeepStream 應用程式可被整合進既有的 **IP-based 廣播媒體基礎設施**中，依標準協定接受外部控制。

## 探索確認（DNS-SD）

可用 **Avahi** 工具驗證網路上 NMOS Registry 是否可被 DNS 服務探索（DNS-SD）發現：
```bash
avahi-browse -r _nmos-register._tcp
```

## 範例應用程式

[[DS640-SA-06-nmos]]（`deepstream-nmos` 參考應用程式）示範如何將任一 DeepStream 應用程式打造為 **NMOS Node**，並以 **Easy-NMOS**（docker-compose）快速架設測試用的 NMOS Registry 與 Controller。

> API 細節請參考標頭檔 `nvdsnmos.h`。

## 相關筆記

- [[DS640-SA-06-nmos]] — 官方NMOS參考應用程式（deepstream-nmos），本功能的實際使用範例
- [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]] — NMOS常搭配的底層UDP/RTP收發插件（基於Rivermax SDK）
