---
title: DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-nmos app)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ref_app_nmos.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-nmos示範如何將DeepStream應用程式做成NMOS Node，支援Receiver/Sender/兩者兼具三種運作模式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - deepstream-nmos
  - NMOS
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-nmos app)

## 功能概述

`deepstream-nmos` 示範如何將**任何 DeepStream 應用程式打造成 NMOS（Networked Media Open Specifications）Node**。它使用 **NvDsNmos** 函式庫來建立、銷毀並內部管理 NMOS Node，該 Node 可透過 **AMWA IS-04 Registration API** 自動在網路上探索並註冊到 NMOS Registry。

本應用程式同時展示如何建立多種視訊/音訊管線、同時執行，並依 NMOS 事件（如 NMOS Controller 送出的 **AMWA IS-05 Connection API** 請求）動態重新設定管線。

## 三種運作模式

| 模式 | 說明 |
|---|---|
| **NMOS Receiver（預設）** | 提供 NMOS Receiver，用來設定 UDP 來源以接收 SMPTE ST 2110-20/-30（未壓縮視訊/音訊）串流，收到後經處理（物件偵測+bbox疊加，視訊適用）渲染到本地視訊/音訊輸出 |
| **NMOS Sender** | 提供 NMOS Sender，用來設定 UDP 輸出端傳送 SMPTE ST 2110-20/-30 串流；傳送內容來自 `videotestsrc`/`audiotestsrc` |
| **NMOS Receiver 與 Sender 兼具** | 同時提供 Receiver（設定UDP來源）與 Sender（設定UDP輸出），資料經處理後從接收端轉送至傳送端 |

## 使用 Easy-NMOS 建立 Registry/Controller

本應用程式運作需要有 NMOS Controller 送出 AMWA IS-05 連線請求。**Easy-NMOS** 是快速建立 NMOS Controller 與 Registry 的工具，設定完成後 Controller 預設執行於：
```
http://nmos-registry.local/admin
```

## NvDsNmos 函式庫支援規格

- **AMWA IS-04**：NMOS Discovery and Registration Specification（基於 Sony `nmos-cpp` 實作）
- **AMWA IS-05**：NMOS Device Connection Management API
- 目前僅支援**未壓縮**視訊（SMPTE ST 2110-20）與音訊（SMPTE ST 2110-30）串流的 Sender/Receiver

## 相關筆記

- [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]] — 本應用程式底層用於接收/傳送 SMPTE 2110 UDP 串流的插件（基於Rivermax SDK）
