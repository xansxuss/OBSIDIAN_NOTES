---
title: DeepStream 7.1 Gst-nvds3dmixer 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvds3dmixer.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvds3dmixer 將 N 路 ds3d/datamap（如相機 + LiDAR）合併成單一 datamap，timeout / force_sync 設定與多感測器融合用法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvds3dmixer
  - DS3D
  - SensorFusion
---

# DeepStream 7.1 Gst-nvds3dmixer 插件

## 一、功能概述

- DS 7.0 引入；載入自訂 **`ds3d::datamixer`** 函式庫
- 將 **N 個 sink pad** 的 buffer 合併到 **1 個 src pad**
- 完全以 YAML 設定（檔案或內嵌）

| 方向 | 內容 |
|------|------|
| 輸入 | N 個 sink pad，各收 `ds3d/datamap` |
| 輸出 | 1 個 src pad，輸出 `ds3d/datamap` |

## 二、GObject 屬性（DS 7.0）

| 屬性 | 說明 |
|------|------|
| `config-content` | 內嵌 YAML |
| `config-file` | YAML 檔路徑 |

多感測器情境：`custom_lib_path: libnvds_3d_multisensor_mixer.so`、`custom_create_function: createMultiSensorMixer`

## 三、config_body

| 鍵 | 說明 | 預設 |
|----|------|------|
| `timeout` | 混合演算法執行間隔（ms），決定**輸出幀率** | 33 |
| `force_sync` | true：等所有輸入都到齊才輸出（輸出速率 = 最慢輸入） | false |
| `output_object2d_key` | NvDsObjectMeta 以 `ds3d::Object2DBbox` 陣列存入輸出 datamap 的 key | 例 `DS3D::Object2DBboxKey` |

## 四、混合方式

所有輸入的 datamap 內容合併成一個輸出 datamap。例：影像輸入的 `kVideoBridge2dData` 與 LiDAR 輸入的 `kLidarXYZI` 同時出現在輸出中；官方範例中 key 帶有輸入索引後綴（如 `+0`、`+1`）以區分來源（此慣例為由範例推斷）。

## 五、設定範例

```yaml
name: multisensor_mixer
type: ds3d::datamixer
in_caps: ds3d/datamap
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_multisensor_mixer.so
custom_create_function: createMultiSensorMixer
config_body:
    timeout: 50        # 每 50 ms 混合一次（約 20 fps）
    force_sync: true   # 等所有輸入到齊
```

```
相機分支：decode → nvstreammux → nvinfer → nvds3dbridge ─► mix.sink_0
LiDAR 分支：ds3d dataloader ─────────────────────────────► mix.sink_1
                                       nvds3dmixer ─► nvds3dfilter（融合推論）─► render
```

> 官方頁面無完整管線，上圖為依 DS3D 元件關係整理的示意；實際範例見 `deepstream-3d-sensor-fusion` / BEVFusion / V2XFusion。

## 相關筆記

- [[DS710-PG-Gst-nvds3dbridge]] — 2D 轉 datamap
- [[DS710-PG-Gst-nvds3dfilter]] — 融合推論 / 對齊
