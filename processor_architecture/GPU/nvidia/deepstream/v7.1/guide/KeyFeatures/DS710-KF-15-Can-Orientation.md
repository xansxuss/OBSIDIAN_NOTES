---
title: DeepStream 7.1 DeepStream Can Orientation App
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Can_Orientation.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-can-orientation-app：以 video template + VPI 樣板比對偵測工業罐體位置與旋轉角度，JPEG/RAW/Basler 輸入設定與比對參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - VPI
  - TemplateMatching
  - 工業檢測
---

# DeepStream 7.1 Can Orientation App

## 一、概述

- 偵測**工業罐體的位置與旋轉角度**
- 架構：`nvdsvideotemplate` 載入自訂函式庫 **`libnvds_vpicanmatch.so`**，以 **VPI** 做電腦視覺樣板比對（非深度學習）
- 輸入：RAW、JPEG、Basler 相機模擬

## 二、準備與執行

```bash
cd sources/apps/sample_apps/deepstream-can-orientation-app
./prepare_sample_data.sh            # 解壓測試 / 參考影像到 data、產生 raw 檔（權限問題加 sudo）
export DISPLAY=:0.0

deepstream-can-orientation-app -c ds_can_orientation_jpg.yaml                                  # JPEG + EGL 顯示
deepstream-can-orientation-app -c ds_can_orientation_raw.yaml -r data/test_samples_raw.grey      # GREY raw + 顯示
deepstream-can-orientation-app -c ds_can_orientation_raw.yaml -r data/test_samples_raw.grey -l   # 效能測試
deepstream-can-orientation-app -c ds_can_orientation_basler_cam.yaml                            # Basler 模擬
```

- Basler 模擬不需實體相機，但需依 README 安裝相依；可用 Pylon Viewer 產生自己相機的 PFS 檔
- 無顯示效能測試：`ds_can_orientation_raw.yaml` 設 `egl_display: false`、`sync: false`、`print_result: false`

## 三、主設定 YAML

| 群組 | 參數 | 說明 |
|------|------|------|
| source | `uri` | decodebin URI（例 multifile JPEG） |
| source | `framerate` | multifile / raw 幀率 |
| source.frame_settings | `format` | GREY / RGBA |
| source.frame_settings | `width` / `height` | raw 尺寸 |
| source.camera | `device_serial_number` / `pfs_path` / `width` / `height` | Basler 設定 |
| video_template | `customlib_name` / `customlib_props` | 自訂函式庫與其設定檔 |
| sink | `egl_display` / `sync` | 顯示 / 同步 |
| debug | `print_result` | 印出方向結果 |

## 四、比對函式庫設定（`config_video_template_can_match.yaml`）

| 參數 | 說明 |
|------|------|
| `radius` | 罐體半徑（cm） |
| `distance` | 相機到罐體距離（cm） |
| `center` | 罐心在輸入影像位置（以寬正規化） |
| `can_width` | 罐寬（以寬正規化） |
| `input_width` / `input_height` | 輸入尺寸 |
| `crop_width` | 比對用展開影像寬度 |
| `target_x` | 參考影像目標中心（px） |
| `ref_image.perimeter` | 參考影像中罐周長（px） |
| `ref_image.image_path` / `image_format`（須 GREY） / `image_width` / `image_height` | 參考影像 |

## 五、建置

```bash
make && make install
```

## 相關筆記

- [[DS710-PG-Gst-nvdsvideotemplate]]
