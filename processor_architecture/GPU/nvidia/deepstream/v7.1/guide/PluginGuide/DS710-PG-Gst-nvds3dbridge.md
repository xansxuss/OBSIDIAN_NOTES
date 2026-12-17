---
title: DeepStream 7.1 Gst-nvds3dbridge 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvds3dbridge.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvds3dbridge 將 2D NVMM 影像與 NvDsObjectMeta 轉成 ds3d/datamap（Frame2D、Object2DBbox），供 DS3D 感測器融合使用。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvds3dbridge
  - DS3D
---

# DeepStream 7.1 Gst-nvds3dbridge 插件

## 一、功能概述

- 透過自訂函式庫載入 **`ds3d::databridge`**，以 YAML 設定（含 sink/src caps）
- 把 **2D 影像世界**接到 **DS3D 世界**
- ⚠️ **不支援** 3D（DS3D 格式）→ 2D（video/x-raw NVMM）反向轉換

| 方向 | 內容 |
|------|------|
| 輸入 | `video/x-raw(memory:NVMM)`（NvBufSurface，可含 NvDsBatchMeta） |
| 輸出 | `ds3d/datamap` |

## 二、GObject 屬性（DS 7.0）

| 屬性 | 說明 |
|------|------|
| `config-content` | 內嵌 YAML |
| `config-file` | YAML 檔路徑 |

載入流程：解析設定 → 設定 caps → 載入 `custom_lib_path` → 以 `custom_create_function` 建立 bridge。

## 三、影像 bridge（`libnvds_3d_video_databridge.so`）轉換內容

| 來源 | 轉換結果 | datamap key |
|------|----------|-------------|
| NvBufSurface 各 surface（`surface_to_image=True`） | `ds3d::Frame2DGuard` | surface 0 → `output_image_key`；surface i → `output_image_key_%d` |
| NvDsBatchMeta 中的 NvDsObjectMeta | `ds3d::Object2DBbox` 陣列 | `output_object2d_key` |

### config_body

| 鍵 | 說明 | 範例 |
|----|------|------|
| `surface_to_image` | 是否把幀包成 datamap 項目 | True / False |
| `output_image_key` | 第一幀的 datamap key（下游 DS3D 元件的輸入） | `DS3D::ColorFrame` |
| `output_object2d_key` | 物件 BBox 陣列 key | `DS3D::Object2DBboxKey` |

## 四、設定範例

```yaml
name: videobridge_2d_to_3d
type: ds3d::databridge
in_caps: video/x-raw(memory:NVMM)
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_video_databridge.so
custom_create_function: createVideoBridge2d3d
config_body:
    surface_to_image: True
    output_image_key: DS3D::ColorFrame
    output_object2d_key: DS3D::Object2DBboxKey
```

典型用途：相機分支（解碼 → nvinfer → **nvds3dbridge**）與 LiDAR 分支一起送進 [[DS710-PG-Gst-nvds3dmixer]]。

## 相關筆記

- [[DS710-PG-Gst-nvds3dfilter]]
- [[DS710-PG-Gst-nvds3dmixer]]
