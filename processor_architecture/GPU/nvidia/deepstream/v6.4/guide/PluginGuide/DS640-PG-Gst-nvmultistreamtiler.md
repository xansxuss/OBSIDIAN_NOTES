---
title: DeepStream 6.4 插件指南 - Gst-nvmultistreamtiler
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvmultistreamtiler.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvmultistreamtiler多路畫面平鋪(tiler)插件，rows/columns/width/height設定、多GPU支援、bbox座標同步縮放。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvmultistreamtiler
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvmultistreamtiler

## 功能概述

`Gst-nvmultistreamtiler`（俗稱 tiler）將批次中**多路畫面合成為單一 2D 平鋪畫面**（composite tile），方便在單一視窗或單一輸出流中同時檢視多路影像。合成的同時，插件也會把 metadata 中的 bounding box 座標依**每一路在平鋪中的縮放比例與位置**做對應轉換，確保疊圖插件（如 [[DS640-PG-Gst-nvdsosd]]）在平鋪畫面上繪製的框線位置正確。插件也維護一份**舊畫面快取**，當某個來源的幀率低於其他來源時，用快取的舊畫面避免平鋪畫面閃爍（顯示黑屏或跳動）。

## 輸入與輸出

- **輸入**：批次化的 Gst Buffer（`NvDsBatchMeta`）；支援格式 NV12/RGBA
- **輸出**：單一合成畫面的 Gst Buffer + 轉換後的 `NvDsBatchMeta`

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `rows` | 平鋪輸出的列數 |
| `columns` | 平鋪輸出的欄數 |
| `width` / `height` | 平鋪輸出整體的像素寬高 |
| `gpu-id` | 執行合成運算所用 GPU（dGPU 限定） |
| `show-source` | 指定只顯示單一來源並放大（`-1` 表示合成顯示所有來源） |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 合成 2D 平鋪畫面 | | DS 2.0 |
| 依平鋪縮放/位置同步轉換 bounding box 座標 | | DS 2.0 |
| 多 GPU 支援 | | DS 2.0 |
| 可設定輸出緩衝記憶體類型（Pinned/Device/Unified） | | DS 3.0 |
| 支援執行期新增來源時重新調整平鋪配置 | | DS 3.0 |

## 相關筆記

- [[DS640-PG-Gst-nvdsosd]] — 通常接在 tiler 之後，在平鋪畫面上疊加框線/文字
- [[DS640-PG-Gst-nvstreammux]] — tiler 上游批次化來源
- [[multi-stream-inference]] — 使用者的多路推論架構，若需要同時顯示多路畫面可參考 tiler 的平鋪配置方式
