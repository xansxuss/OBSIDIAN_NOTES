---
title: DeepStream 7.1 Gst-nvdspreprocess 插件（Alpha）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdspreprocess.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdspreprocess 自訂前處理插件：PGIE/SGIE 模式、ROI 分群設定、custom library 介面與搭配 nvinfer input-tensor-meta 的用法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdspreprocess
  - ROI
  - 前處理
---

# DeepStream 7.1 Gst-nvdspreprocess 插件（Alpha）

## 一、功能概述

- 可由使用者擴充的前處理元件，透過 **custom library hook** 處理輸入串流
- 每路串流可有不同需求（例如各自的 ROI）；**需求相同的串流會被分組一起處理**
- 預設函式庫：對 ROI 做縮放 + 格式轉換 → 組成原始 tensor → 以 user meta 傳給下游

| 模式 | 說明 |
|------|------|
| PGIE | 對 ROI 或整張幀做前處理，供主推論 |
| SGIE | 對 ROI / 幀內偵測到的物件做前處理，供次級推論（DS 6.2 起） |

| 方向 | 內容 |
|------|------|
| 輸入 | 影像 Gst buffer、NvDsBatchMeta、`config-file` |
| 輸出 | 影像 Gst buffer、NvDsBatchMeta + 批次層級 user meta `GstNvDsPreProcessBatchMeta`（含原始 tensor 與縮放後 ROI） |

## 二、設定檔（Key File 格式）

### `[property]`

| 參數 | 說明 |
|------|------|
| `enable` | 啟用；0 = passthrough |
| `unique-id` | 產生 metadata 的 ID |
| `gpu-id` | GPU 編號（僅 dGPU） |
| `process-on-frame` | 1 = PGIE、0 = SGIE |
| `target-unique-ids` | 為哪些 gie-ID 準備 tensor |
| `operate-on-gie-id` | 處理哪個 GIE 的 metadata（`process-on-frame=1` 時忽略） |
| `network-input-order` | 0 NCHW、1 NHWC、2 CUSTOM |
| `network-input-shape` | 網路輸入維度（依 input-order 排列），例 `60;3;368;640` |
| `maintain-aspect-ratio` | 縮放保持長寬比 |
| `symmetric-padding` | 對稱補邊（需搭配 maintain-aspect-ratio） |
| `processing-width` / `processing-height` | ROI 縮放後尺寸 |
| `scaling-buf-pool-size` / `tensor-buf-pool-size` | buffer pool 大小 |
| `network-color-format` | 0 RGB、1 BGR、2 GRAY |
| `tensor-data-type` | 0 FP32、1 UINT8、2 INT8、3 UINT32、4 INT32、5 FP16 |
| `tensor-name` | 網路輸入層名稱 |
| `scaling-pool-memory-type` | 0 預設、1 CUDA pinned、2 CUDA device、3 CUDA unified、4 surface array |
| `scaling-pool-compute-hw` | 0 預設、1 GPU、2 VIC |
| `scaling-filter` | 0 nearest、1 bilinear、2~5 Algo~Algo4、6 預設 |
| `custom-lib-path` | custom library `.so` 路徑 |
| `custom-tensor-preparation-function` | tensor 準備函式名稱 |

### `[group-<id>]`

| 參數 | 說明 |
|------|------|
| `src-ids` | 套用此群組的來源 ID |
| `custom-input-transformation-function` | 群組轉換函式名稱 |
| `process-on-roi` | 1 = 處理 ROI、0 = 整張幀（`process-on-frame=1` 時忽略） |
| `roi-params-src-<id>` | 每個 ROI：`left;top;width;height`（可連續多組） |
| `operate-on-class-ids` | 要處理的類別（SGIE） |
| `process-on-all-objects` | 處理所有物件，不限 ROI 內（SGIE） |
| `draw-roi` / `roi-color` | 繪製 ROI 及顏色 `R;G;B;A` |
| `input-object-min/max-width/height` | 物件尺寸過濾 |

### `[user-configs]`（以字串 key-value 傳給 library）

| 函式庫 | 參數 |
|--------|------|
| 預設 `nvdspreprocess_lib` | `pixel-normalization-factor`、`offsets`（各通道均值，乘上正規化係數）、`mean-file` |
| 序列前處理 `libnvds_custom_sequence_preprocess.so`（3D 動作辨識用） | `channel-scale-factors`、`channel-mean-offsets`、`stride`（≥1）、`subsample`（≥0） |

## 三、GObject 屬性

`unique-id`、`gpu-id`、`config-file`、`enable`、`process-on-frame`、`target-unique-ids`、`operate-on-gie-id`

## 四、Custom Library 介面

| 介面 | 作用 | 設定鍵 | 範例函式名 |
|------|------|--------|-----------|
| `custom_transform` | 群組轉換（縮放 + 格式轉換） | `custom-input-transformation-function` | `CustomTransformation` |
| `custom_tensor_function` | 由轉換後 ROI / 幀組成 tensor | `custom-tensor-preparation-function` | `CustomTensorPreparation` |

預設函式庫已實作兩個介面，適用 2D 卷積 NCHW/NHWC 模型。

## 五、設定範例

```ini
[property]
enable=1
process-on-frame=1
network-input-order=0
network-input-shape=60;3;368;640
processing-width=640
processing-height=368
network-color-format=0
tensor-data-type=0
tensor-name=Input_1
custom-lib-path=/opt/nvidia/deepstream/deepstream/lib/gst-plugins/libcustom2d_preprocess.so
custom-tensor-preparation-function=CustomTensorPreparation

[group-0]
src-ids=0;1;2;3
custom-input-transformation-function=CustomTransformation
process-on-roi=1
roi-params-src-0=0;540;900;500;960;0;900;500

[user-configs]
pixel-normalization-factor=0.031
offsets=77.5;21.2;11.8
```

官方範例檔：`/opt/nvidia/deepstream/deepstream/sources/gst-plugins/gst-nvdspreprocess/config_preprocess.txt`、`config_preprocess_sgie.txt`

> ⚠️ 官方文件不一致：鍵名寫 `roi-params-src-<id>`，但範例出現 `roi-params-0`；`roi-color` 範例寫成 `roi_color`。使用前請以實際版本測試。

## 六、搭配 nvinfer 使用

```bash
# PGIE
... ! nvvideoconvert ! nvdspreprocess config-file=config_preprocess.txt \
    ! nvinfer config-file-path=config_infer_primary.txt input-tensor-meta=1 batch-size=N ! ...

# PGIE + SGIE
nvinfer unique-id=1 input-tensor-meta=1 \
  ! nvdspreprocess config-file=config_preprocess_sgie.txt \
  ! nvinfer config-file-path=config_infer_secondary_vehicletypes.txt input-tensor-meta=1 unique-id=3
```

- 每個使用前處理 tensor 的 nvinfer 都要設 `input-tensor-meta=1`
- nvinfer 的 `batch-size` 應等於前處理後的 ROI / 物件數

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — `input-tensor-meta` 相關行為
- [[DS710-PG-Gst-nvinferserver]] — `input_tensor_from_meta`
- [[DS800-PG-Gst-nvdspreprocess]] — DS 8.0 版本（可對照）
