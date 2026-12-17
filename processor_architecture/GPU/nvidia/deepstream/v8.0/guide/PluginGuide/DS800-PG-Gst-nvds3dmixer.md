---
title: DeepStream 8.0 Gst-nvds3dmixer 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvds3dmixer.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvds3dmixer將N路ds3d/datamap(如相機+LiDAR)合併成單一datamap，timeout/force_sync設定與多感測器融合用法。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvds3dmixer
  - DS3D
  - SensorFusion
---

# DeepStream 8.0 Gst-nvds3dmixer 插件

## 一、功能概述

- 載入自訂 **`ds3d::datamixer`** 函式庫
- 將 **N 個 sink pad** 的 buffer 合併到 **1 個 src pad**
- 完全以 YAML 設定（檔案或內嵌）

| 方向 | 內容 |
|------|------|
| 輸入 | N 個 sink pad，各收 `ds3d/datamap` |
| 輸出 | 1 個 src pad，輸出 `ds3d/datamap` |

## 二、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `config-content` | 內嵌 YAML |
| `config-file` | YAML 檔路徑 |

多感測器情境：`custom_lib_path: libnvds_3d_multisensor_mixer.so`、`custom_create_function: createMultiSensorMixer`

## 三、config_body

| 鍵 | 說明 | 預設 |
|----|------|------|
| `timeout` | 混合演算法執行間隔（ms），決定**輸出幀率** | 33 |
| `force_sync` | true：等所有輸入都到齊才輸出 | false |
| `output_object2d_key` | NvDsObjectMeta 以 `ds3d::Object2DBbox` 陣列存入輸出 datamap 的 key | 例 `DS3D::Object2DBboxKey` |

## 四、設定範例

```yaml
name: multisensor_mixer
type: ds3d::datamixer
in_caps: ds3d/datamap
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_multisensor_mixer.so
custom_create_function: createMultiSensorMixer
config_body:
    timeout: 50
    force_sync: true
```

```
相機分支：decode → nvstreammux → nvinfer → nvds3dbridge ─► mix.sink_0
LiDAR 分支：ds3d dataloader ─────────────────────────────► mix.sink_1
                                       nvds3dmixer ─► nvds3dfilter（融合推論）─► render
```

## 相關筆記

- [[DS800-PG-Gst-nvds3dbridge]] — 2D 轉 datamap
- [[DS800-PG-Gst-nvds3dfilter]] — 融合推論 / 對齊
