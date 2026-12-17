---
title: DeepStream 6.4 插件指南 - Gst-nvds3dfilter
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvds3dfilter.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvds3dfilter自DS6.1起支援，DS3D資料過濾插件，YAML設定載入自訂ds3d::datafilter函式庫(如光達推論)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvds3dfilter
  - nvidia
  - DS3D
---

# DeepStream 6.4 插件指南 - Gst-nvds3dfilter

## 功能概述

`Gst-nvds3dfilter`（自 **DS 6.1** 起支援）屬於 **DS3D（3D 感測器融合）** 系列插件，是一個客製化插件，提供自訂函式庫介面以載入 `ds3d::datafilter` 元件。插件完全透過 **YAML 格式**內容或檔案來設定，`sink_caps`/`src_caps` 也可透過設定檔配置。

> DS3D 系列插件主要用於光達（LiDAR）、深度攝影機等多模態感測器融合應用（參見官方 `deepstream-3d-*` 系列範例應用）。

## 輸入與輸出

- **輸入**：`NvDs3DBuffer`，或含 `NVDS_3D_DATAMAP_META_TYPE` user meta 的 `NvDsBatchMeta`

## 主要設定

| 屬性 | 說明 | 首次支援版本 |
|---|---|---|
| `config-content` | 直接內嵌 YAML 格式設定內容 | DS 6.1 |
| `config-file` | YAML 設定檔路徑 | DS 6.1 |

YAML 設定內容中需指定：
- `custom_lib_path`：自訂函式庫路徑（如 `libnvds_tritoninferfilter.so`）
- `custom_create_function`：建立 filter 實例的函式名稱
- `config_body`：傳給自訂函式庫的額外設定（如 `in_streams: [color, depth]`）

## 官方支援的 DS3D Data Filter 自訂函式庫

| 用途 | 函式庫 |
|---|---|
| 多模態 Triton 推論（如光達） | `libnvds_tritoninferfilter.so` |

## 座標轉換（光達對齊相關概念）

本插件常搭配光達到相機的座標轉換使用，公式概念：
`output = matrix_multiply(P_rect[2], R0_rect, Tr_velo_to_cam, input_lidar_point)`
其中 `R0_rect`、`Tr_velo_to_cam`、`P_rect` 均需轉為 4x4 矩陣（`lidar_to_cam_extrinsic` = `R0_rect × Tr_velo_to_cam` 的 3x4 矩陣）。

## 相關筆記

- [[DS640-PG-Gst-nvdsucx]] — 另一常搭配多模態/多節點感測器應用使用的跨網路傳輸插件

> 註：`Gst-nvds3dbridge` 與 `Gst-nvds3dmixer` 兩個同屬 DS3D 系列的插件經查證為 **DS 7.0 才新增**（`config-content`/`config-file` 首次支援版本均為 DS 7.0），**DS 6.4 尚不包含這兩個插件**，故本專案 DS 6.4 PluginGuide 不建立對應筆記。
