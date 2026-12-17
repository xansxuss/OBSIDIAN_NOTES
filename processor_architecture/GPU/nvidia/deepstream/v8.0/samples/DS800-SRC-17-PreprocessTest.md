---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-preprocess-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-preprocess-test/deepstream_preprocess_test.cpp
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-preprocess-test 原始碼解析：nvdspreprocess 依群組ROI自訂前處理產生原始張量，nvinfer以input-tensor-meta跳過自身前處理，解析ROI層級分割/分類/張量輸出meta
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NvDsPreprocess
---

# deepstream-preprocess-test 原始碼解析

> 檔案：`deepstream_preprocess_test.cpp`（約 752 行）。示範 `nvdspreprocess` 插件：依「群組」自訂 ROI 前處理規則，產生原始張量（raw tensor）掛為 batch 層級 user meta，讓 `nvinfer` 直接吃張量、跳過自己的前處理。

## 一、管線拓樸

```
(多路 uridecodebin) → nvstreammux → queue1 → nvdspreprocess → queue2
  → pgie(input-tensor-meta=TRUE)(探針) → queue3 → nvmultistreamtiler
  → queue4 → nvvideoconvert → queue5 → nvdsosd → queue6 → sink
```

與 [[DS800-SRC-16-NvdsanalyticsTest]] 相同的「每級之間插 queue」寫法，差異在於多插入 `nvdspreprocess`，且 `nvinfer` 的設定改為吃預先準備好的張量而非自己做前處理。

## 二、程式碼功能分類

### 1. 關鍵屬性：`input-tensor-meta=TRUE`——nvinfer 跳過自身前處理

```c
g_object_set(G_OBJECT(pgie), "input-tensor-meta", TRUE,
             "config-file-path", infer_config_file, NULL);
```
這是本範例最核心的一行：告訴 `nvinfer` 直接使用上游 `nvdspreprocess` 已經準備好的原始張量（存在 `GstNvDsPreProcessBatchMeta` 中），而不要自己對 frame 做縮放／normalize 等前處理。對應元件參數詳見 [[DS800-EXT-24-NvDsInference]]（`input-tensor-meta` 屬性）。

### 2. 命令列參數：雙設定檔 + 多 URI 的位移規則

```c
usage: <nvdspreprocess-config-file> <nvinfer-config-file> [uri1] ... [uriN]
inferserver: -t inferserver <nvdspreprocess-config-file> <nvinferserver-config-file> [uri1] ... [uriN]
```
與單一設定檔範例不同，本篇需要**兩個**設定檔（`nvdspreprocess` 的分群 ROI 規則檔 + `nvinfer`/`nvinferserver` 的推論設定檔），因此一般模式 URI 從 `argv[3]` 開始、`inferserver` 模式從 `argv[5]` 開始（`num_sources = argc - 3` / `argc - 5`）。兩個設定檔都用 `realpath()` 轉成絕對路徑再傳給元件屬性。

### 3. 探針解析三種 ROI 層級輸出 meta（`pgie_src_pad_buffer_probe`）

```cpp
for (auto &roi_meta : preprocess_batchmeta->roi_vector) {
  // (a) 分割輸出：NVDSINFER_SEGMENTATION_META
  NvDsInferSegmentationMeta *segmeta = ...;
  // 逐像素 class_map 寫成 .bin 檔：segout_frame_<N>_src_<S>_roi_<R>_<W>x<H>.bin

  // (b) 分類輸出：NVDSINFER_TENSOR_OUTPUT_META
  NvDsInferTensorMeta *tensor_meta = ...;
  // 手動在 output buffer 中找最大機率的 class_id，對照 m_Labels 印出標籤

  // (c) 分類器 meta：roi_meta.classifier_meta_list
  // 與一般物件分類一樣讀 NvDsLabelInfo，疊字到該 ROI 對應的 frame
}
```
`preprocess_batchmeta->roi_vector` 是 `nvdspreprocess` 依設定檔分群的每一個 ROI（可以是完整 frame 也可以是框選區域）處理結果容器，每個 `roi_meta` 內各自掛載分割／分類／張量三種可能的輸出 meta，依 `meta_type` 判斷要用哪種方式解讀——這是本範例程式碼量最大的部分，也示範了 `nvdspreprocess` 輸出資料結構的完整走訪方式。

### 4. `parse_labels_file`——標準分類標籤檔解析（以 `;` 分隔多組標籤）

```cpp
std::getline(labels_file, line, '\n');
while ((pos = line.find(delim, oldpos)) != std::string::npos) { ... }  // delim = ';'
m_Labels.push_back(l);
```
支援單行內以 `;` 分隔多組同義標籤（常見於多輸出層分類模型），解析後存入 `m_Labels`（`vector<vector<string>>`），供上方張量輸出的 class_id 比對使用。程式碼中此函式的呼叫被註解掉（`//parse_labels_file(...)`），需使用者依實際模型標籤檔手動啟用。

### 5. `#if 0` / `#if 1` 區塊——保留的除錯/替代路徑

檔案內大量使用 `#if 0`（停用 `pgie_sink_pad_buffer_probe`，用於在 `nvdspreprocess` 之後立即確認 batch meta 是否存在）與多處被註解掉的 `config-file`/`config-file-path` 候選路徑（resnet50 分類、語意分割、MNIST 灰階模型等），這些是官方開發過程中測試不同前處理情境留下的程式碼片段，使用時需依實際設定檔取捨啟用。

## 三、與其他範例的關係

- `input-tensor-meta` 的相對情境是 [[DS800-SRC-07-AppsrcCudaTest]]（直接手動建構 NvBufSurface 餵給 appsrc）——兩者都繞過了標準輸入路徑，一個繞過前處理，一個繞過來源元件。
- Frame／Object 層級 User Meta 的走訪樣板同 [[DS800-SRC-16-NvdsanalyticsTest]]、[[DS800-SRC-14-UserMetadataTest]]。
- `nvinfer` 的 `input-tensor-meta` 屬性詳見 [[DS800-EXT-24-NvDsInference]]。

## 相關筆記

- [[DS800-EXT-24-NvDsInference]]
- [[DS800-SRC-16-NvdsanalyticsTest]]
- [[DS800-SRC-07-AppsrcCudaTest]]
