---
title: DeepStream 6.4 官方文件 - DeepStream 3D Depth Camera App
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_3D_Depth_Camera.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-3d-depth-camera範例，Intel RealSense D435深度相機，ds3d::dataloader/datafilter/datarender兩種管線(2D渲染/3D點雲)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - DS3D
  - RealSense
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream 3D Depth Camera App

## 功能概述

`deepstream-3d-depth-camera` 範例應用程式（位於 `sources/apps/sample_apps/deepstream-3d-depth-camera`）示範如何將**深度相機資料從 2D 帶入 3D 世界**，深度與彩色資料擷取元件使用 **Intel® RealSense™ D435 系列**深度相機。本應用程式奠基於 [[DS640-Tutorial-DS3D]] 所述的 **ds3d::dataloader / datafilter / datarender** 三元件框架。

## 前置需求

- 安裝 Intel RealSense D400 系列 USB 相機，並以 `realsense-viewer` 驗證相機連線與韌體版本
- D435 相機的深度量測範圍約為 **0.3～3 公尺**
- 若在 DeepStream container 內執行，需確保 `docker run` 指令有掛載相機裝置

## 管線一：深度彩色擷取到 2D 渲染

由 `ds_3d_realsense_depth_capture_render.yaml` 設定，包含 2 個元件：
- `ds3d::dataloader`（載入 `libnvds_3d_dataloader_realsense.so`，透過 `createRealsenseDataloader` 函式建立，輸出串流設為 `[color, depth]`）：負責深度/彩色資料擷取
- `ds3d::datarender`（GLES 2D 渲染）：直接將深度圖以使用者設定的線性色彩渲染輸出

`Gst-appsrc` 負責將 `dataloader` 接入 DeepStream 管線。

## 管線二：深度擷取到 3D 點雲渲染

由 `ds_3d_realsense_depth_to_point_cloud.yaml` 設定，流程為：深度擷取 → **3D點雲處理與對齊** → 帶有色彩的3D點雲渲染：
- `ds3d::dataloader`：與管線一相同，並額外輸出彩色/深度感測器的**內部參數（intrinsic）**，以及深度對彩色感測器的**外部參數（extrinsic）**
- `ds3d::datafilter`（由 [[DS640-PG-Gst-nvds3dfilter]] 插件載入）：產生 **3D 點雲資料**與 **UV 座標對應圖**，輸出為新的 `ds3d/datamap` 資料
- `ds3d::datarender`（point-render）：接收點雲資料做 **3D 點雲渲染**

設定範例中的深度範圍、視角參數：
```yaml
min_depth: 0.3   # 公尺
max_depth: 2.0   # 公尺
near: 0.01       # 透視最近點
far: 10.0        # 透視最遠點
fov: 40.0        # 視角(FOV)
```

## 相關筆記

- [[DS640-Tutorial-DS3D]] — ds3d三元件框架總覽手冊
- [[DS640-PG-Gst-nvds3dfilter]] — 本應用程式3D點雲管線所使用的datafilter插件
- [[DS640-KF-09-3D-Lidar-Inference]] — 另一採用相同ds3d框架的3D感測應用（光達而非深度相機）
