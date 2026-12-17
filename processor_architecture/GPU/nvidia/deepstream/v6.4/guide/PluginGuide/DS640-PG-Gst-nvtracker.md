---
title: DeepStream 6.4 插件指南 - Gst-nvtracker
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvtracker.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvtracker追蹤插件，NvMultiObjectTracker參考函式庫(IOU/NvDCF/DeepSORT)、低階函式庫介面、Gst屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvtracker
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvtracker

## 功能概述

`Gst-nvtracker` 讓 DeepStream 管線能呼叫一個**低階追蹤函式庫（low-level tracker library）**，為偵測出的物件跨畫面持續追蹤並賦予唯一 ID。插件本身是一個**轉接層（adapter）**：它負責把輸入畫面與偵測結果組織成低階函式庫要求的資料結構，實際追蹤演算法則在低階函式庫中實作，任何實作 `NvDsTracker API`（`sources/includes/nvdstracker.h`）的函式庫都可以被載入使用。插件原始碼本身即隨 SDK 開源釋出於 `sources/gst-plugins/gst-nvtracker/`，方便使用者直接修改。

## 官方參考實作：NvMultiObjectTracker 函式庫

SDK 內建 `NvMultiObjectTracker` 函式庫，提供三種追蹤演算法參考實作：

| 追蹤器 | 原理 | 備註 |
|---|---|---|
| **IOU Tracker** | 以偵測框之間的 Intersection-Over-Union（交並比）做資料關聯 | 完全不處理像素資料，計算效率最高；`tracker_confidence` 固定為 1.0 |
| **NvDCF** | NVIDIA 改良的 Discriminative Correlation Filter（判別式相關濾波器），結合視覺追蹤能力與資料關聯、狀態估測器 | 需要實際讀取影像畫面（NV12/RGBA），能輸出有意義的 `tracker_confidence` 值（寫入 `NvDsObjectMeta`） |
| **DeepSORT** | 官方 DeepSORT 演算法的重新實作，採用深度餘弦度量學習（deep cosine metric learning）搭配 Re-ID 神經網路做資料關聯 | 同樣需要讀取影像畫面；`tracker_confidence` 固定為 1.0 |

## 輸入與輸出

- **輸入**：批次化的 Gst Buffer（來自多路輸入來源的畫面批次）+ `NvDsBatchMeta`；NvDCF/DeepSORT 支援的色彩格式為 NV12 與 RGBA，IOU 則完全不需要影像畫面資料
- **輸出**：原封不動的 Gst Buffer（未修改）+ 更新後的 `NvDsBatchMeta`（新增追蹤後的物件座標、追蹤信心值、物件 ID）

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `tracker-width` / `tracker-height` | 內部用於追蹤運算時縮放到的解析度（需為 32 的倍數），由低階函式庫查詢後插件再做轉換 |
| `ll-lib-file` | 低階追蹤函式庫（`.so`）的路徑，例如 `libnvds_nvmultiobjecttracker.so` |
| `ll-config-file` | 低階函式庫自己的設定檔（如 `config_tracker_NvDCF_perf.yml`），未指定時低階函式庫會採用內建預設值 |
| `gpu-id` | 運算所用 GPU（dGPU 限定） |
| `enable-batch-process` | 若低階函式庫支援，啟用將多路輸入串流合併為單一批次送入低階函式庫（而非逐路分別呼叫），可提升吞吐量 |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 可設定寬高之追蹤解析度 | | — |
| 多串流批次處理支援 | 若低階函式庫宣告支援批次能力，可將多路輸入畫面以單一批次送入低階函式庫 | DS 4.0 |
| Tracking-ID 顯示開關 | 可啟用/停用畫面上追蹤 ID 的顯示 | DS 5.0 |

## 相關筆記

- [[DS640-PG-01-MetaData]] — `object_id`/`tracker_confidence` 寫入的 `NvDsObjectMeta` 結構
- [[DS640-PG-Gst-nvinfer]] — nvtracker 上游的物件偵測插件
- [[project-556-ai-alert]] — 使用者的多路推論告警系統，若需要跨幀追蹤ID（而非逐幀獨立偵測），nvtracker是DeepStream內建的現成選項
