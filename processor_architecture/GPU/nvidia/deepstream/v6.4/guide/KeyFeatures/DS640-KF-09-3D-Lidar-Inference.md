---
title: DeepStream 6.4 官方文件 - DeepStream Lidar Inference App (Alpha)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_3D_Lidar_Inference.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-lidar-inference-app(Alpha)，PointPillarNet TAO模型透過Triton推論光達點雲，產生3D物件框，支援檔案輸出與GLES 3D渲染兩種管線。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - DS3D
  - Lidar
  - Triton
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Lidar Inference App (Alpha)

## 功能概述

`deepstream-lidar-inference-app`（位於 `sources/apps/sample_apps/deepstream-lidar-inference-app`，目前為 **Alpha** 階段）示範**光達點雲資料的端到端推論**：從資料集檔案讀取點雲資料，送往 **Triton 推論伺服器**，以 **PointPillarNet**（NVIDIA TAO 預訓練模型，基於 PointPillar 架構）進行推論，輸出結果為物件的 **3D 邊界框（3D bounding box）**。本應用同樣建立在 [[DS640-Tutorial-DS3D]] 所述的 **ds3d** 框架之上。

## 兩種管線模式

依據不同的應用程式設定檔，載入以下兩種管線之一：

| 管線 | 設定檔 | 流程 |
|---|---|---|
| 1. Triton推論+檔案輸出 | `config_lidar_triton_infer.yaml` | 光達點雲 → Triton 3D點雲推論 → 3D物件資料輸出至檔案 |
| 2. Triton推論+3D渲染 | `config_lidar_source_triton_render.yaml` | 光達點雲 → Triton 3D點雲推論 → GLES 3D渲染（含3D邊界框顯示） |

## 核心元件（Lidar Triton filter）

管線核心為 `ds3d::datafilter` 類型的 **lidarfilter** 元件：

```yaml
name: lidarfilter
type: ds3d::datafilter
in_caps: ds3d/datamap
...
```

該元件以 **TAO PointPillarNet 模型**對點雲資料進行推論，回傳各物件的 3D 邊界框座標。渲染管線則額外使用 `ds3d::datarender` 元件（`createLidarDataRender` 函式，由 `libnvds_3d_gl_datarender.so` 載入）將推論結果以 3D 邊界框疊加於點雲上渲染顯示。

## 前置需求

- 準備 **PointPillarNet** 模型與 **Triton Inference Server** 環境（推論採 Triton 方式，詳見 [[DS640-PG-Gst-nvinferserver]]）
- 需安裝 GStreamer-1.0 相關套件與 X11 用戶端函式庫（用於3D渲染顯示）
- 詳細測試資源準備與 Triton CAPI/gRPC 環境設定，請參考 `deepstream-lidar-inference-app/README`

## 與其他 DS3D 應用的關係

本應用程式與 [[DS640-KF-08-3D-Depth-Camera]] 同屬 **ds3d** 框架下的範例，皆使用 `ds3d::dataloader` / `datafilter` / `datarender` 三元件模式，差異在於感測器類型（光達 vs. 深度相機）與推論模型（PointPillarNet vs. 無推論）。

> **版本備註**：更進階的 **多模態光達+攝影機融合**（如 BEVFusion、V2XFusion，透過 `deepstream-3d-lidar-sensor-fusion` 範例）為 **DS 7.0 以後**才新增的功能，DS 6.4 尚不支援，故未另立筆記。

## 相關筆記

- [[DS640-Tutorial-DS3D]] — ds3d三元件框架總覽手冊
- [[DS640-KF-08-3D-Depth-Camera]] — 另一採用相同ds3d框架的3D感測應用
- [[DS640-PG-Gst-nvinferserver]] — Triton推論相關插件
