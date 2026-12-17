---
title: DeepStream 7.1 Gst-nvdspostprocess 插件（Alpha）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdspostprocess.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdspostprocess 自訂推論後處理插件：解析 nvinfer/nvinferserver tensor 輸出為物件或分類 metadata，YAML 設定與串接用法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdspostprocess
  - 後處理
---

# DeepStream 7.1 Gst-nvdspostprocess 插件（Alpha）

## 一、功能概述

- 對推論插件（nvinfer / nvinferserver）的 **tensor 輸出**做自訂後處理
- 支援**偵測**與**分類**模型；解析邏輯放在以屬性指定的 post-process 函式庫中
- 把後處理從推論插件中**拆出來**，方便替換解析邏輯

| 方向 | 內容 |
|------|------|
| 輸入 | 影像 buffer、NvDsBatchMeta、`NvDsInferTensorMeta` |
| 輸出 | 影像 buffer + 原批次 metadata，附加物件或分類 metadata |

| 模型類型 | 結果 | 版本 |
|----------|------|------|
| 偵測 | 物件 metadata | DS 6.1 |
| 分類 | 分類屬性 metadata | DS 6.1 |

內建解析支援：YOLO（V3、V3-tiny、V2、V2-tiny）、FasterRCNN、SSD。

> DS 7.1 版本說明：本插件可接收**自訂前處理產生的輸出 tensor metadata**（見 [[DS710-RN]]）；插件頁面未詳述此變更。

## 二、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `gpu-id` | GPU 編號（僅 dGPU） |
| `postprocesslib-name` | 低階後處理函式庫路徑 |
| `postprocesslib-config-file` | YAML 設定檔路徑 |

## 三、YAML 設定

### `property` 群組

| 參數 | 說明 |
|------|------|
| `gpu-id` | GPU |
| `process-mode` | 1 primary（整幀）、2 secondary（物件） |
| `gie-unique-id` / `operate-on-gie-id` | GIE ID（secondary 用） |
| `network-type` | 0 偵測、1 分類 |
| `num-detected-classes` | 類別數 |
| `cluster-mode` | 1 DBSCAN、2 NMS、3 DBSCAN+NMS、4 不分群 |
| `output-blob-names` | 輸出層名稱（分號分隔） |
| `labelfile-path` / `classifier-threshold` | 標籤檔 / 分類閾值 |
| `parse-bbox-func-name` / `parse-classifier-func-name` | 自訂解析函式 |

### `class-attrs-all` / `class-attrs-<id>`

`topk`、`nms-iou-threshold`、`pre-cluster-threshold`、`post-cluster-threshold`、`eps`、`dbscan-min-score`

```yaml
property:
  gpu-id: 0
  process-mode: 1
  num-detected-classes: 4
  gie-unique-id: 1
  cluster-mode: 2
  network-type: 0
  labelfile-path: labels.txt
  output-blob-names: output_cov/Sigmoid;output_bbox/BiasAdd

class-attrs-all:
  topk: 20
  nms-iou-threshold: 0.5
  pre-cluster-threshold: 0.2
```

範例檔：`config_detector.yml`、`config_classifier_car_color.yml`（插件原始碼目錄）

## 四、自訂解析函式庫

- 預設函式庫：`postprocesslib_impl`
- 可自行提供函式庫並以設定鍵指定解析函式名稱
- 未指定分類函式 → 使用 softmax parser；未指定 BBox 函式 → 使用 SDK ResNet parser
- **每個推論插件需各自搭配一個 nvdspostprocess 實例**

## 五、與推論插件整合

| 推論插件 | 設定 |
|----------|------|
| nvinfer | `output-tensor-meta=1`（附加原始 tensor）+ `network-type=100`（other，關閉內建解析） |
| nvinferserver | `output_control { output_tensor_meta: true }` + `infer_config { postprocess { other {} } }` |

```
nvinfer（primary，關閉後處理）→ nvdspostprocess (config_detector.yml)
→ nvinfer（vehicle make）→ nvdspostprocess (config_classifier_vehicle_make.yml)
→ nvinfer（vehicle type）→ nvdspostprocess (config_classifier_vehicle_type.yml)
→ nvmultistreamtiler → nvvideoconvert → nvdsosd → sink
```

每個 nvdspostprocess 設 `postprocesslib-name=./postprocesslib_impl/libpostprocess_impl.so` 與各自的 `postprocesslib-config-file`。Sink：dGPU `nveglglessink`、Jetson `nv3dsink`。

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — `output-tensor-meta`
- [[DS710-PG-Gst-nvdspreprocess]] — 前處理（對應的前端插件）
