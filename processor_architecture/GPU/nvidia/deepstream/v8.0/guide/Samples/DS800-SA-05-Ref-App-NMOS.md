---
title: "DeepStream 8.0 參考應用程式 — deepstream-nmos"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_ref_app_nmos.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 deepstream-nmos參考應用，示範如何將DeepStream應用包裝為NMOS Node並接受NMOS Controller控制
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 參考應用
  - NMOS
  - 廣播級媒體
---

## 概述

`deepstream-nmos` 示範如何將任一 DeepStream 應用程式包裝成一個 **NMOS Node**，可建立多組 Video/Audio pipeline 並同時執行，並能依照 NMOS 事件（例如 NMOS Controller 送出的 AMWA IS-05 Connection API 請求）動態重新配置。

> NMOS（Networked Media Open Specifications）規格詳見 [AMWA NMOS Specs](https://specs.amwa.tv/nmos/)。底層依賴 [[DS800-EXT-xx-NvDsNmos]]／NvDsNmos 函式庫（支援 SMPTE ST 2110-20/-30 未壓縮影音串流）。

## 三種運作模式

1. **NMOS Receiver（預設模式）**：應用程式提供 NMOS Receiver，可被設定以接收 SMPTE ST 2110-20/-30 UDP 串流
2. **NMOS Sender**：將處理後的結果以 UDP Sink 送出，由 NMOS Sender 設定傳輸參數
3. **Receiver + Sender 混合模式**：同時接收 UDP 來源並處理後，再以 NMOS Sender 送出結果

## 設定 NMOS Registry 與 Controller

官方建議使用 **Easy-NMOS**（一套簡化部署 NMOS Registry 與 Controller 的工具）快速建置測試環境：

- 前提：主機已安裝 Docker 與 Docker Compose
- 透過 Easy-NMOS 啟動後，即可用 NMOS Controller 對 `deepstream-nmos` 應用程式下達連線設定指令（如啟用/停用某個 Sender 或 Receiver、更新傳輸參數）

## 相關 API

函式庫標頭檔為 `nvdsnmos.h`，核心資料結構包含 `NvDsNmosAppConfig`（整體應用設定，如 PGIE 啟用、HTTP port、來源/輸出數量）、`NvDsNmosSrcConfig`、`NvDsNmosSinkConfig` 等，用於描述 NMOS Node 的 Sender/Receiver 組態。

## 相關筆記

- [[DS800-EXT-xx-NvDsNmos]]（若已建立 NvDsNmos Extension 筆記，請以實際檔名連結）
- [[DS800-SA-07-Sample-Configs-Streams]] — 範例串流與設定檔
- [[DS800-SA-03-Ref-App-Deepstream]] — 基礎參考應用架構比較
