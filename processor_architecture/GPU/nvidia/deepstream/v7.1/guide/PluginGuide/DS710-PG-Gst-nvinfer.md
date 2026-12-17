---
title: DeepStream 7.1 Gst-nvinfer 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvinfer.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvinfer TensorRT 推論插件：運作模式、設定檔 property / class-attrs 參數、GObject 屬性、分群演算法與 tensor/分割 metadata 輸出。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvinfer
  - TensorRT
  - 推論
---

# DeepStream 7.1 Gst-nvinfer 插件

## 一、功能概述

- 對已帶有 `NvDsBatchMeta` 的批次 NV12/RGBA 緩衝區執行 **TensorRT 推論**
- 先將幀轉換（格式轉換、縮放）至網路輸入尺寸，再做前處理：

  $$y = \text{net-scale-factor} \times (x - \text{mean})$$

- 三種模式：

| 模式 | 輸入來源 |
|------|----------|
| Primary（主推論） | 整張幀 |
| Secondary（次級推論） | 上游 metadata 中的物件 |
| Preprocessed tensor input | 來自 [[DS710-PG-Gst-nvdspreprocess]] 的 tensor |

- 支援串接推論（cascaded inference）；上游有 tracker 時，次級分類器結果可依物件 ID 快取

## 二、輸入 / 輸出

| 方向 | 內容 |
|------|------|
| 輸入 | 帶 NvDsBatchMeta 的 Gst Buffer；ONNX 模型；TAO 加密模型（需 key）；TAO 轉換器產生的 TensorRT engine；任何 TensorRT 支援的 layer |
| 控制 | `config-file-path` 指定設定檔；**GObject 屬性會覆蓋設定檔值** |
| 輸出 | 原 Gst Buffer（未修改）+ 依網路類型附加 `NvDsObjectMeta`、`NvDsClassifierMeta`、`NvDsInferSegmentationMeta`、`NvDsInferTensorMeta` |

支援網路類型：多類別物件偵測、多標籤分類、語意分割、實例分割。

## 三、功能演進（節錄）

| 功能 | 版本 |
|------|------|
| 多模式、非同步次級推論、可設定批次大小、多 GPU、interval、class-ID 操作 | DS 2.0 |
| ONNX 模型 | DS 3.0 |
| 灰階輸入、tensor 輸出為 meta、分割模型、保持長寬比、自訂 CUDA engine | DS 4.0 |
| Explicit full-dimension 網路、NMS 分群、即時更新 engine、可設定縮放濾鏡與運算硬體、實例分割（MaskRCNN） | DS 5.0 |
| TAO ONNX、NHWC 輸入、input tensor meta | DS 6.0 |
| BBox 裁切至 ROI 邊界 | DS 6.2 |

其他：DBSCAN 分群、IPlugin 自訂 layer、FP16/INT8、YOLO / FasterRCNN 支援。

## 四、設定檔 `[property]` 群組（唯一必要群組）

### 模型與 engine

| 參數 | 說明 | 型別 / 值 |
|------|------|-----------|
| `model-file` | 模型檔路徑 | String |
| `proto-file` | prototxt 路徑 | String |
| `onnx-file` | ONNX 模型路徑 | String |
| `model-engine-file` | 序列化 engine 路徑 | String |
| `tlt-encoded-model` / `tlt-model-key` | TAO 加密模型與金鑰 | String |
| `int8-calib-file` | INT8 校正檔 | String |
| `custom-network-config` | 自訂 CUDA engine 網路設定 | String |
| `engine-create-func-name` | 自訂 TensorRT engine 建立函式（例：`NvDsInferYoloCudaEngineGet`） | String |
| `custom-lib-path` | 自訂實作函式庫 | String |
| `workspace-size` | Engine workspace（MB） | Int > 0 |
| `force-implicit-batch-dim` | 兩者皆支援時強制 implicit batch | Bool |
| `network-mode` | 推論精度：0 FP32、1 INT8、2 FP16、3 BEST | Int |
| `output-io-formats` | 輸出型別與排列：`layer:dtype:order;…`（dtype: fp32/fp16/int32/int8；order: chw/chw2/chw4/hwc8/chw16/chw32） | String |
| `layer-device-precision` | 每層精度與裝置：`layer:precision:device;…`（device: gpu/dla） | String |
| `enable-dla` / `use-dla-core` | 使用 DLA 及核心編號（開發中） | Bool / Int ≥ 0 |

### 網路類型與運作模式

| 參數 | 說明 | 值 |
|------|------|-----|
| `network-type` | 0 偵測、1 分類、2 語意分割、3 實例分割 | Int |
| `process-mode` | 1 Primary、2 Secondary | Int |
| `gie-unique-id` | 本 GIE 的 ID（寫入 metadata） | Int > 0 |
| `operate-on-gie-id` | 要處理哪個上游 GIE 的結果 | Int > 0 |
| `operate-on-class-ids` | 要處理的上游類別，-1 = 全部 | 分號分隔整數 |
| `filter-out-class-ids` | 濾除的類別 | 分號分隔整數 |
| `batch-size` | 每批幀數 / 物件數 | Int > 0 |
| `interval` | 每次推論間跳過的批次數（Primary） | Int > 0 |
| `input-tensor-from-meta` | 使用前處理 tensor（Primary） | Bool |

### 前處理

| 參數 | 說明 |
|------|------|
| `net-scale-factor` | 像素正規化係數 |
| `offsets` | 各通道減去的均值（分號分隔） |
| `mean-file` | PPM 格式均值檔 |
| `model-color-format` | 0 RGB、1 BGR、2 GRAY |
| `network-input-order` | 0 NCHW、1 NHWC |
| `maintain-aspect-ratio` | 縮放時保持長寬比 |
| `symmetric-padding` | 對稱補邊（預設非對稱） |
| `scaling-filter` | 縮放濾鏡（見 `NvBufSurfTransform_Inter`） |
| `scaling-compute-hw` | 0 平台預設、1 GPU、2 VIC（僅 Jetson） |

> 啟用 input tensor meta 時，以上前處理參數與 `process-mode` 皆被忽略。

### 偵測 / 分類 / 分割

| 參數 | 適用 | 說明 |
|------|------|------|
| `num-detected-classes` | 偵測 | 類別數 |
| `labelfile-path` | 偵測、分類 | 標籤檔 |
| `cluster-mode` | 偵測 | 分群演算法 0~4（見第七節） |
| `enable-dbscan` | 偵測 | **已棄用**，改用 `cluster-mode` |
| `parse-bbox-func-name` | 偵測 | 自訂 BBox 解析函式（預設內建 ResNet parser） |
| `parse-bbox-instance-mask-func-name` | 實例分割 | 實例遮罩解析函式（**必填**，例：`NvDsInferParseCustomMrcnnTLT`） |
| `crop-objects-to-roi-boundary` | 偵測 | BBox 裁切至 ROI 邊界 |
| `parse-classifier-func-name` | 分類 | 自訂分類解析（預設 softmax） |
| `classifier-threshold` | 分類 | 最低標籤機率 |
| `classifier-async-mode` | 次級分類 | 非同步輸出（需 tracker ID） |
| `classifier-type` | 分類 | 分類器描述字串 |
| `secondary-reinfer-interval` | 次級 | 物件重新推論間隔（幀） |
| `input-object-min-width/height`、`input-object-max-width/height` | 次級 | 物件尺寸過濾（max 為 0 則停用） |
| `segmentation-threshold` | 分割 | 像素信心閾值，低於則 class = -1 |
| `segmentation-output-order` | 分割 | 0 NCHW、1 NHWC |
| `output-tensor-meta` | 全部 | 附加原始 tensor 輸出為 meta |
| `output-instance-mask` | 實例分割 | 物件 meta 附加實例遮罩 |
| `tensor-meta-pool-size` | 全部 | 輸出 tensor meta pool 大小 |

## 五、`[class-attrs-all]` / `[class-attrs-<class-id>]` 群組（偵測器用）

| 參數 | 說明 |
|------|------|
| `threshold` | 偵測閾值 |
| `pre-cluster-threshold` / `post-cluster-threshold` | 分群前 / 後閾值 |
| `eps` | groupRectangles 與 DBSCAN 的 epsilon |
| `group-threshold` | groupRectangles 合併閾值（0 停用） |
| `minBoxes` | DBSCAN 最少鄰居數（0 停用） |
| `dbscan-min-score` | 鄰居信心總和下限 |
| `nms-iou-threshold` | NMS IOU 閾值 |
| `roi-top-offset` / `roi-bottom-offset` | 排除上 / 下方區域 |
| `detected-min-w/h`、`detected-max-w/h` | 輸出物件尺寸限制（max 為 0 停用） |
| `topk` | 只保留前 K 個偵測（-1 停用） |

## 六、GObject 屬性

| 屬性 | 說明 | 範圍 |
|------|------|------|
| `config-file-path` | 設定檔路徑 | String |
| `process-mode` | 1 Primary、2 Secondary | Int |
| `unique-id` | GIE ID | 0 ~ 4294967295 |
| `infer-on-gie-id` | 上游 GIE ID | 0 ~ 4294967295 |
| `operate-on-class-ids` | 類別 ID，**冒號分隔**（例 `1:2:4`） | Int array |
| `filter-out-class-ids` | 濾除類別，分號分隔 | Int array |
| `model-engine-file` | Engine 路徑 | String |
| `batch-size` | 批次大小 | 1 ~ 4294967295 |
| `interval` | 跳過批次數 | 0 ~ 32 |
| `gpu-id` | GPU 編號（僅 dGPU） | Int |
| `raw-output-file-write` | 原始輸出寫檔 | Bool |
| `raw-output-generated-callback` / `-userdata` | 原始輸出 callback 指標（gst-launch 無法設定） | Pointer |
| `output-tensor-meta` / `output-instance-mask` / `input-tensor-meta` / `crop-objects-to-roi-boundary` | 同設定檔 | Bool |

> ⚠️ 分隔符號差異：`operate-on-class-ids` 在**設定檔用分號**，作為 **GObject 屬性用冒號**。

## 七、分群模式 `cluster-mode`

| 值 | 演算法 | 說明 |
|----|--------|------|
| 0 | OpenCV `groupRectangles()` | 合併尺寸、位置相近的框 |
| 1 | DBSCAN | eps 範圍內鄰居數足夠者成群，每群輸出一個正規化框 |
| 2 | NMS | 保留最高信心框，移除 IOU 超過閾值者 |
| 3 | Hybrid（DBSCAN + NMS） | DBSCAN 去除離群並分群，NMS 選最終框 |
| 4 | 不分群 | 原樣回傳（實例分割用） |

## 八、Tensor / 分割 Metadata 輸出

| 項目 | Tensor Meta | Segmentation Meta |
|------|-------------|-------------------|
| 結構 | `NvDsInferTensorMeta` | `NvDsInferSegmentationMeta` |
| meta type | `NVDSINFER_TENSOR_OUTPUT_META` | `NVDSINFER_SEGMENTATION_META` |
| 位置（Primary） | `NvDsFrameMeta.frame_user_meta_list` | 同左 |
| 位置（Secondary） | `NvDsObjectMeta.obj_user_meta_list` | 同左 |

在下游 pad probe 中遍歷 `NvDsUserMeta`，比對 `meta_type` 取得。參考範例：`sources/apps/sample_apps/deepstream_infer_tensor_meta-test.cpp`。

## 九、自訂解析與 engine 函式

- 介面標頭：`sources/includes/nvdsinfer_custom_impl.h`
- 透過 `custom-lib-path` 載入 `.so`，以 `parse-*-func-name` / `engine-create-func-name` 指定函式名稱
- 串接推論範例參考 `deepstream-test2`

## 十、平台差異

| 項目 | 說明 |
|------|------|
| DLA | 僅 Jetson AGX Orin / Orin NX（開發中） |
| `scaling-compute-hw` | dGPU 預設 GPU；Jetson 預設 VIC；值 2（VIC）僅 Jetson |
| `gpu-id` | 僅 dGPU |
| UFF 模型 | **TensorRT 10.3 已移除 UFF 支援** |
| `input-tensor-meta` | 啟用時 `batch-size` 必須等於 nvdspreprocess 設定的 ROI 總數 |

## 相關筆記

- [[DS710-PG-Gst-nvinferserver]] — Triton 推論插件
- [[DS710-PG-Gst-nvdspreprocess]] — 自訂前處理
- [[DS800-PG-Gst-nvinfer]] — DS 8.0 版本（可對照）
