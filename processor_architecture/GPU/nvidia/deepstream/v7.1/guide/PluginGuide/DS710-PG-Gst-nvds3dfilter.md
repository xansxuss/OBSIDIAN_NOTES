---
title: DeepStream 7.1 Gst-nvds3dfilter 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvds3dfilter.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvds3dfilter 載入 ds3d::datafilter 自訂函式庫處理 ds3d/datamap，支援多模態 Triton 推論、LiDAR/相機對齊、深度轉點雲。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvds3dfilter
  - DS3D
  - LiDAR
---

# DeepStream 7.1 Gst-nvds3dfilter 插件

## 一、功能概述

- 可客製化插件，從自訂函式庫載入 **`ds3d::datafilter`** 元件
- **完全以 YAML 設定**（檔案或內嵌內容），sink / src caps 也由設定決定
- 預設 caps 為 `ds3d/datamap`

| 方向 | 內容 |
|------|------|
| 輸入 | `NvDs3DBuffer`，或帶 `NVDS_3D_DATAMAP_META_TYPE` user meta 的 NvDsBatchMeta |
| 輸出 | 同上兩種形式 |
| sink caps | 由 `in_caps` 解析 |
| src caps | 由 `out_caps` 解析 |

## 二、GObject 屬性（DS 6.1）

| 屬性 | 說明 |
|------|------|
| `config-file` | YAML 設定檔路徑 |
| `config-content` | 內嵌 YAML 內容 |

## 三、YAML 結構

| 欄位 | 說明 |
|------|------|
| `name` | filter 實例名稱 |
| `type` | 元件類型，例 `ds3d::datafilter` |
| `in_caps` / `out_caps` | 輸入 / 輸出 caps |
| `custom_lib_path` | 自訂函式庫路徑 |
| `custom_create_function` | 建立 filter 的工廠函式 |
| `config_body` | 函式庫專屬設定 |
| `link_to` | 連結下游元件（對齊範例中出現） |

## 四、內建自訂函式庫

| Filter | 函式庫 | 建立函式 | 用途 |
|--------|--------|----------|------|
| 多模態 Triton 推論 | `libnvds_tritoninferfilter.so` | `createLidarInferenceFilter` | 多感測器推論 |
| 資料對齊 | `libnvds_3d_alignment_datafilter.so` | `createLidarAlignmentFilter` | LiDAR / 相機內外參對齊 |
| 深度轉點雲 | `libnvds_3d_depth2point_datafilter.so` | `createDepth2PointFilter` | 影像深度 → 3D 點雲 |

### 對齊 filter 重點

- 輸入 `kLidarXYZI` → 經 AL_TR_1 ~ AL_TR_3 轉換 → 輸出 `kLidarXYZIAligned`
- AL_TR_3（投影到相機）只在 `align_to_intrinsic: true` 時執行

| `config_body` 鍵 | 說明 |
|------------------|------|
| `cam_width` / `cam_height` | 相機解析度 |
| `cam_intrinsic` | 3×4 內參（column-major） |
| `lidar_to_cam_extrisic` | LiDAR→相機 3×4 外參（column-major） |
| `max_points` | 最大點數 |
| `mem_pool_size` | 記憶體池大小 |
| `lidar_element_size` | 3 = XYZ、4 = XYZI |

```yaml
name: lidar_alignment
type: ds3d::datafilter
in_caps: ds3d/datamap
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_alignment_datafilter.so
custom_create_function: createLidarAlignmentFilter
config_body:
  cam_width: 1242
  cam_height: 375
  max_points: 242180
  lidar_element_size: 4
  align_to_intrinsic: true
  # cam_intrinsic / lidar_to_cam_extrisic 依實際標定填入
```

## 五、DS3D 元件家族

| 元件 | 對應插件 | 作用 |
|------|----------|------|
| `ds3d::datafilter` | nvds3dfilter | 處理 / 轉換 datamap |
| `ds3d::databridge` | [[DS710-PG-Gst-nvds3dbridge]] | 2D 影像 → datamap |
| `ds3d::datamixer` | [[DS710-PG-Gst-nvds3dmixer]] | 多路 datamap 合併 |
| `ds3d::dataloader` / `ds3d::datarender` | appsrc/appsink 型 | 載入感測資料 / 渲染（見 DS3D 教學） |

## 相關筆記

- [[DS710-PG-Gst-nvds3dbridge]]
- [[DS710-PG-Gst-nvds3dmixer]]
