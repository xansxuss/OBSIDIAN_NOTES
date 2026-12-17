---
title: DeepStream 7.1 DeepStream 3D Action Recognition App
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_Action.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-3d-action-recognition：序列批次 2D/3D 動作辨識（ActionRecognitionNet 5 類）、原生與 Triton 執行、設定群組與 stride/subsample 序列前處理。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - ActionRecognition
  - nvdspreprocess
---

# DeepStream 7.1 3D Action Recognition App

## 一、概述

- 位置：`sources/apps/sample_apps/deepstream-3d-action-recognition`
- **序列批次**為基礎的 3D / 2D 動作辨識：`Gst-nvdspreprocess` + 自訂**序列前處理函式庫**做時間與 ROI 空間批次 → `Gst-nvinfer`
- 分類結果轉為 OSD metadata 顯示

## 二、模型

NGC `tao_iva_action_recognition_pretrained`（Version 5）：
- `resnet18_3d_rgb_hmdb5_32`（3D）
- `resnet18_2d_rgb_hmdb5_32`（2D）

5 類：push、fall_floor、walk、run、ride_bike

## 三、執行

前置：下載模型、在設定檔設 `uri-list`、`export DISPLAY=:0.0`

| 模式 | 設定檔 | 設定 |
|------|--------|------|
| 3D 原生 | `deepstream_action_recognition_config.txt` | `preprocess-config=config_preprocess_3d_custom.txt`、`infer-config=config_infer_primary_3d_action.txt` |
| 3D Triton | `deepstream_triton_action_recognition_config.txt` | `preprocess-config=config_preprocess_3d_custom.txt`、`triton-infer-config=config_triton_infer_primary_3d_action.txt` |
| 2D 原生 | 同 3D 原生 | `..._2d_custom.txt`、`config_infer_primary_2d_action.txt` |
| 2D Triton | 同 3D Triton | `..._2d_custom.txt`、`config_triton_infer_primary_2d_action.txt` |

```bash
deepstream-3d-action-recognition -c deepstream_action_recognition_config.txt
./deepstream-3d-action-recognition -c deepstream_triton_action_recognition_config.txt
```

Triton CAPI / gRPC 切換見 `sources/TritonOnnxYolo/README`。

## 四、`[action-recognition]` 群組

| 參數 | 說明 |
|------|------|
| `uri-list` | 來源（分號分隔） |
| `display-sync` | 依時間戳記同步顯示 |
| `preprocess-config` | nvdspreprocess 設定 |
| `infer-config` / `triton-infer-config` | nvinfer / nvinferserver 設定 |
| `muxer-height` / `muxer-width` | streammux 輸出尺寸 |
| `muxer-batch-timeout` | batched push timeout（µs） |
| `tiler-height` / `tiler-width` | tiler 輸出尺寸 |
| `debug` | 0 關、1 debug、2 verbose |
| `enable-fps` | 畫面顯示 FPS |

## 五、序列前處理 `[user-configs]`

| 參數 | 說明 |
|------|------|
| `channel-scale-factors` | 各通道縮放係數 |
| `channel-mean-offsets` | 各通道均值偏移 |
| `stride` | 連續序列間的滑動步距（≥ 1） |
| `subsample` | 序列內抽幀率（≥ 0） |

| 設定 | 行為 |
|------|------|
| `subsample=1` | 使用幀 1、3、5、7… |
| `subsample=0, stride=1` | 批次 A 從幀 1、批次 B 從幀 2 開始 |
| `subsample=0, stride=2` | 批次 A 從幀 1、批次 B 從幀 3 開始 |
| `subsample=1, stride=2` | 先抽幀，再對抽幀結果滑動 |

### 輸入形狀

- `network-input-order=2`（CUSTOM）
- 3D（NCDHW / NCSHW）：`network-input-shape=4;3;32;224;224`
- 2D（NSHW）：`network-input-shape=4;96;224;224`（96 = 3 通道 × 32 幀）

## 六、建置

```bash
cd sources/apps/sample_apps/deepstream-3d-action-recognition
make && make install
```

## 相關筆記

- [[DS710-PG-Gst-nvdspreprocess]] — `libnvds_custom_sequence_preprocess.so`
