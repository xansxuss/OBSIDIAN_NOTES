---
title: DeepStream 7.1 DeepStream 3D Lidar Inference App
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_Lidar_Inference.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-lidar-inference-app：讀點雲檔 → Triton PointPillarNet 3D 偵測 → 檔案輸出或 GLES 渲染，元件與 YAML 參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - LiDAR
  - PointPillars
  - DS3D
---

# DeepStream 7.1 3D Lidar Inference App

## 一、概述

- 端對端 LiDAR 點雲 **3D 物件偵測**：讀點雲檔 → **PointPillarNet**（TAO，PointPillar 架構）經 **Triton** 推論 → 3D BBox 寫檔或 GLES 3D 渲染
- 已知問題：TensorRT 8.5 對此模型 FP16 有 bug → 退回 FP32

## 二、準備

```bash
sudo apt-get install libgstreamer-plugins-base1.0-dev libgstreamer1.0-dev \
  libgstrtspserver-1.0-dev libx11-dev libyaml-cpp-dev
```

依 app 目錄 README 取得測試資源、設定 Triton C API / gRPC 環境。

## 三、執行

| 設定檔 | 用途 |
|--------|------|
| `configs/config_lidar_source_triton_render.yaml` | 推論 + GLES 點雲與 BBox 渲染 |
| `configs/config_lidar_triton_infer.yaml` | 推論 + 3D BBox 寫檔 |

```bash
deepstream-lidar-inference-app -c configs/config_lidar_source_triton_render.yaml
deepstream-lidar-inference-app -c configs/config_lidar_triton_infer.yaml
```

## 四、管線元件

```
lidarsource (dataloader) → lidarfilter (nvds3dfilter + tritoninferfilter) → lidarrender (檔案 / GLES)
```

| 元件 | 函式庫 / 建立函式 |
|------|------------------|
| 載入器 | `libnvds_lidarfileread.so` / `createLidarFileLoader` |
| 推論 filter | `libnvds_tritoninferfilter.so` / `createLidarInferenceFilter`（前處理：`libnvds_lidar_custom_preprocess_impl.so` / `CreateInferServerCustomPreprocess`） |
| 寫檔 | `libnvds_lidarfilewrite.so` / `createLidarFileDataRender` |
| GLES 渲染 | `libnvds_3d_gl_datarender.so` / `createLidarDataRender` |

| 模型 I/O | 型別 | 形狀 |
|----------|------|------|
| `points` | FP32 | [1, 204800, 4] |
| `num_points` | INT32 | [1] |
| `output_boxes` | FP32 | [1, 393216, 9] |
| `num_boxes` | INT32 | [1] |

標籤：Vehicle、Pedestrian、Cyclist；後處理：NMS（IOU 閾值 + top-N）

## 五、YAML 參數

### LidarFileLoader
`data_config_file`（點雲檔清單）、`points_num`（例 204800）、`lidar_datatype`（FP32/FP16/INT8/INT32）、`mem_type`（目前僅 `cpu`）、`mem_pool_size`、`output_datamap_key`（例 `DS3D::LidarXYZI`）、`file_loop`

### LidarInferenceFilter
`in_streams: [lidar]`、`mem_pool_size`、`model_inputs` / `model_outputs`、`input_tensor_mem_type`（`GpuCuda` / `CpuCuda`）、`custom_preprocess_lib_path` / `custom_preprocess_func_name`、`labels`、`postprocess_nms_iou_thresh`（例 0.01）、`postprocess_pre_nms_top_n`（範例 YAML 寫 `postprocess_nms_top_n`，注意拼字）、`config_file`（例 `triton_mode_CAPI.txt`）、`gpu_id`、`filter_input_datamap_key`

### LidarFileDataRender
`frames_save_path`、`input_datamap_key`（例 `DS3D::Lidar3DBboxRawData`）

### LidarDataRender
`title`、`streams`、`width` / `height`、`block`、`view_position` / `view_target` / `view_up`、`near` / `far` / `fov`、`lidar_color`（例 `[0,255,0]`）、`lidar_data_key`、`element_size`（4 XYZI / 3 XYZ）、`lidar_bbox_key`、`enable_label`

## 六、建置

```bash
cd sources/apps/sample_apps/deepstream-lidar-inference-app
sudo make && sudo make install
```

## 相關筆記

- [[DS710-Tutorial-DS3D]]
- [[DS710-KF-01-3D-Sensor-Fusion]]
