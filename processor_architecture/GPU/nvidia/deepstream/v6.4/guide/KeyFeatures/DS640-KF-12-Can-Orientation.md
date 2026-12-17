---
title: DeepStream 6.4 官方文件 - DeepStream Can Orientation App
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Can_Orientation.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-can-orientation-app範例，VPI樣板比對偵測工業罐體位置與旋轉角度，支援JPEG/Raw/Basler相機輸入。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - VPI
  - 工業應用
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Can Orientation App

## 功能概述

`deepstream-can-orientation-app` 範例應用程式（位於 `sources/apps/sample_apps/deepstream-can-orientation-app`）示範**工業應用**場景：偵測**罐體（can）的位置與旋轉角度**。核心技術為 **VPI（Vision Programming Interface）**樣板比對（template matching）：載入自訂函式庫 `libnvds_vpicanmatch.so`，透過 [[DS640-PG-Gst-nvdsvideotemplate]] 插件執行 **CV-based VPI 樣板比對**，與參考影像（reference image）比對求出目標罐體的中心位置與旋轉角度。

## 支援的輸入來源

| 輸入型態 | 說明 |
|---|---|
| **JPEG 輸入** | 使用 `decodebin` 經 `multifile://` URI 讀取一系列JPEG測試影像 |
| **Raw 格式輸入** | 直接讀取原始灰階(GREY)或RGBA格式的影格資料，需指定寬高 |
| **Basler 相機模擬** | 不需實體 Basler 相機即可模擬測試；亦可透過 Pylon Viewer 設定實體相機產生新的PFS設定檔 |

## 主要設定群組（YAML）

| 群組 | 屬性 | 說明 |
|---|---|---|
| `source` | `uri` | decodebin 讀取來源URI |
| `source` | `framerate` | 多檔/Raw來源的播放幀率 |
| `source.frame_settings` | `format` / `width` / `height` | Raw格式的色彩格式(`GREY`/`RGBA`)與影格尺寸 |
| `video_template` | `customlib_name` | 指向 `libnvds_vpicanmatch.so` 的路徑 |
| `video_template` | `customlib_props` | 自訂函式庫設定檔，如 `config-file:config_video_template_can_match.yaml` |
| `sink` | `egl_display` / `sync` | 是否啟用EGL顯示、是否依時間戳同步 |
| `ref_image` | `perimeter` | 參考影像中罐體的周長（像素） |
| `ref_image` | `image_path` / `image_format` | 參考影像路徑與格式（須為GREY灰階） |

## 建置與執行

```bash
# 前置：解壓測試樣本與參考影像、產生Raw格式樣本
./prepare_sample_data.sh

# 從原始碼建置
make
make install

# 執行JPEG測試
$ deepstream-can-orientation-app -c ds_can_orientation_jpg.yaml

# 執行Raw格式效能測試
$ deepstream-can-orientation-app -c ds_can_orientation_raw.yaml -r data/test_samples_raw.grey -l

# Basler相機模擬測試
$ deepstream-can-orientation-app -c ds_can_orientation_basler_cam.yaml
```

> 若遇檔案權限問題可改用 `sudo` 執行；需先正確匯出 `DISPLAY` 環境變數（如 `export DISPLAY=:0.0`）。

## 相關筆記

- [[DS640-PG-Gst-nvdsvideotemplate]] — 本應用程式所依賴的自訂影像處理範本插件
