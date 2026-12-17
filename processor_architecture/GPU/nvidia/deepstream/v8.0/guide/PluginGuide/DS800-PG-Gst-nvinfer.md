---
title: "DeepStream 8.0 Plugin Guide — Gst-nvinfer"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvinfer.html
author:
published:
created: 2026-11-20
description: Gst-nvinfer TensorRT 推論插件的功能、推論模式、設定檔格式與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - TensorRT
  - nvinfer
  - 推論
---

## 功能概述

Gst-nvinfer 使用 NVIDIA TensorRT 對影像進行推論，是 DeepStream pipeline 的核心推論插件。

- 上游需提供批次化的 NV12 或 RGBA buffer，並已附加 `NvDsBatchMeta`
- 插件自動做格式轉換與縮放，底層透過 `libnvds_infer` 完成前處理與推論
- **前處理公式**：`y = net-scale-factor × (x − mean)`，mean 來自 mean file 或設定檔 `offsets`
- 支援的網路類型：多類別物件偵測、多標籤分類、語意分割、實例分割
- 支援自訂 IPlugin 層、自訂 bounding box 解析函式（參考 `nvdsinfer_custom_impl.h`）

---

## 輸入與輸出

| 類別 | 內容 |
|------|------|
| 輸入 | Gst Buffer、NvDsBatchMeta、ONNX / TAO 加密模型 / TensorRT engine |
| 控制參數（GObject） | Batch size、推論間隔（interval）、輸出 tensor meta、實例遮罩輸出 |
| 輸出 | 原始 Gst Buffer + 推論 metadata（NvDsObjectMeta / NvDsClassifierMeta / NvDsInferSegmentationMeta / NvDsInferTensorMeta） |

> GObject 屬性的值會覆寫設定檔中的對應值。

---

## 推論模式

| 模式 | 說明 |
|------|------|
| **Primary** | 對整張影格推論 |
| **Secondary** | 對上游（tracker / detector）已加入 metadata 的物件進行推論，支援串接推論 |
| **Preprocessed Tensor Input** | 略過插件內前處理，直接使用上游 `Gst-nvdspreprocess` 附加的 `GstNvDsPreProcessBatchMeta` 張量 |

> Secondary 模式搭配 tracker 時：物件首次出現或面積增加 20% 以上才重新推論，其餘直接使用快取結果以節省運算。

---

## 設定檔格式（Key File）

採用 freedesktop Key File 格式，主要分組：

- `[property]`：唯一必填群組，設定一般行為
- `[class-attrs-all]`：套用於所有類別的偵測參數
- `[class-attrs-<class-id>]`：針對特定類別的偵測參數

### `[property]` 常用鍵

| 類別 | 鍵名 | 用途 |
|------|------|------|
| 模型 | `onnx-file`、`model-engine-file`、`tlt-encoded-model`、`tlt-model-key` | 指定模型或 engine 檔 |
| 網路類型 | `network-type`（0 偵測、1 分類、2 語意分割、3 實例分割） | 網路類型 |
| 精度 | `network-mode`（0 FP32、1 INT8、2 FP16、3 BEST） | 推論精度 |
| 前處理 | `net-scale-factor`、`offsets`、`mean-file`、`model-color-format`（0 RGB、1 BGR、2 GRAY） | 正規化參數 |
| 縮放 | `maintain-aspect-ratio`、`symmetric-padding`、`scaling-filter`、`scaling-compute-hw` | 縮放策略 |
| 推論控制 | `batch-size`、`interval`、`gie-unique-id`、`process-mode`（1 主、2 次） | 批次與模式 |
| 物件篩選 | `operate-on-gie-id`、`operate-on-class-ids`、`filter-out-class-ids` | 操作對象 |
| 自訂 | `parse-bbox-func-name`、`custom-lib-path`、`cluster-mode`、`labelfile-path` | 解析與聚類 |
| 輸出 | `output-tensor-meta`、`output-instance-mask`、`input-tensor-from-meta` | 輸出控制 |
| 硬體 | `enable-dla`、`use-dla-core`、`workspace-size` | DLA 與記憶體 |

### `[class-attrs-…]` 常用鍵

- **閾值**：`threshold`、`pre-cluster-threshold`、`post-cluster-threshold`
- **聚類**：`eps`、`group-threshold`、`minBoxes`、`dbscan-min-score`、`nms-iou-threshold`
- **過濾**：`roi-top-offset`、`roi-bottom-offset`、`detected-min-w`、`detected-min-h`、`topk`

---

## 聚類演算法（cluster-mode）

| 值 | 演算法 | 說明 |
|----|--------|------|
| 0 | GroupRectangles | OpenCV 方法，依矩形相似度分群 |
| 1 | DBSCAN | 密度分群，合併有效群集為單一框 |
| 2 | NMS | 依 IOU 門檻移除重疊框，保留高信心度者 |
| 3 | Hybrid | 先 DBSCAN 再 NMS（去離群點後去重疊） |
| 4 | 無聚類 | 直接輸出所有候選框（實例分割常用） |

> `enable-dbscan` 已棄用，請改用 `cluster-mode`。

---

## 主要 Gst Properties

| 屬性 | 用途 |
|------|------|
| `config-file-path` | 設定檔路徑 |
| `process-mode` | 1 主推論 / 2 次推論 |
| `unique-id` | 此 GIE 產生 metadata 的唯一 ID |
| `infer-on-gie-id` | 次推論時操作的上游 GIE ID |
| `operate-on-class-ids` | 操作的類別 ID（冒號分隔） |
| `batch-size` | 每批推論的影格或物件數 |
| `interval` | 略過推論的連續批次數 |
| `gpu-id` | 指定 GPU（僅 dGPU） |
| `output-tensor-meta` | 是否輸出原始張量 metadata |
| `output-instance-mask` | 是否輸出實例遮罩 metadata |
| `input-tensor-meta` | 使用上游前處理張量 |
| `model-engine-file` | 預先產生的序列化 engine 路徑 |

---

## Metadata 存取

- **Tensor metadata**：開啟 `output-tensor-meta` 後
  - 主推論 → 附加到 `frame_user_meta_list`，型別 `NVDSINFER_TENSOR_OUTPUT_META`
  - 次推論 → 附加到 `obj_user_meta_list`
- **Segmentation metadata**：附加為 `NvDsInferSegmentationMeta`，型別 `NVDSINFER_SEGMENTATION_META`
- 範例：`deepstream_infer_tensor_meta-test.cpp`

---

## 相關筆記

- [[DS800-PG-Gst-nvinferserver]] — Triton 推論插件
- [[DS800-PG-Gst-nvtracker]] — 物件追蹤插件
- [[DS800-GS-Ch1-Welcome]] — 架構概觀
