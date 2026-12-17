---
title: DeepStream 7.1 DeepStream 3D Depth Camera App
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_Depth_Camera.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-3d-depth-camera：RealSense 深度擷取 → 2D 深度渲染 / 3D 點雲轉換與渲染，DS3D 元件設定與建置。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - DS3D
  - RealSense
  - PointCloud
---

# DeepStream 7.1 3D Depth Camera App

## 一、前置需求

- GStreamer、Base Plugins、gstrtspserver、X11、`libyaml-cpp-dev`
- **RealSense SDK（librealsense2）≥ 2.48**
- Intel RealSense **D400 系列**（參考 D435），先用 `realsense-viewer` 確認並更新韌體

```bash
sudo apt-get install libgstreamer-plugins-base1.0-dev libgstreamer1.0-dev \
  libgstrtspserver-1.0-dev libx11-dev libyaml-cpp-dev
sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo bionic main" -u
sudo apt-get install librealsense2-utils librealsense2-dev
```

容器內執行需掛裝置（如 `--device /dev/video0`）並 `export DISPLAY=:0.0`。

## 二、兩條管線

### 管線 1：深度 / 彩色擷取 → 2D 渲染（`ds_3d_realsense_depth_capture_render.yaml`）

```
realsense_dataloader (ds3d::dataloader, appsrc) → depth-render (ds3d::datarender, GLES 2D, appsink)
```

### 管線 2：深度 → 3D 點雲 → 渲染（`ds_3d_realsense_depth_to_point_cloud.yaml`）

```
realsense_dataloader（另輸出內參、深度→彩色外參）
  → point2cloud_datafilter（nvds3dfilter：深度轉點雲 + UV map 對齊彩色）
  → point-render（彩色 3D 點，滑鼠拖曳旋轉）
```

```bash
deepstream-3d-depth-camera -c ds_3d_realsense_depth_capture_render.yaml
deepstream-3d-depth-camera -c ds_3d_realsense_depth_to_point_cloud.yaml
```

## 三、元件設定

| 元件 | type | 函式庫 | 建立函式 |
|------|------|--------|---------|
| realsense_dataloader | `ds3d::dataloader` | `libnvds_3d_dataloader_realsense.so` | `createRealsenseDataloader` |
| point2cloud_datafilter | `ds3d::datafilter` | `libnvds_3d_depth2point_datafilter.so` | `createDepth2PointFilter` |
| depth-render（2D） | `ds3d::datarender` | `libnvds_3d_gl_datarender.so` | `createDepthStreamDataRender` |
| point-render（3D） | `ds3d::datarender` | `libnvds_3d_gl_datarender.so` | `createPointCloudDataRender` |

| 參數 | 說明 |
|------|------|
| `min_depth` / `max_depth` | 2D 深度範圍（公尺；D435 約 0.3~3 m） |
| `min_depth_color` / `max_depth_color` | 深度色彩對應 `[R,G,B]`，中間值內插 |
| `view_position` / `view_target` / `view_up` | 3D 相機（類 `gluLookAt`） |
| `near` / `far` / `fov` | 投影（類 `gluPerspective`） |

`ds3d::userapp` 除錯：`enable_debug`、`dump_depth`、`dump_color`、`dump_points`（float XYZ）

```yaml
name: realsense_dataloader
type: ds3d::dataloader
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_dataloader_realsense.so
custom_create_function: createRealsenseDataloader
config_body:
  streams: [depth, color]
```

## 四、建置

```bash
cd sources/apps/sample_apps/deepstream-3d-depth-camera
# Makefile 中 CUDA_VER 設為 12.2（官方原文；7.1 實際 CUDA 為 12.6，依環境調整）
make && make install
```

## 相關筆記

- [[DS710-Tutorial-DS3D]]
- [[DS710-PG-Gst-nvds3dfilter]]
