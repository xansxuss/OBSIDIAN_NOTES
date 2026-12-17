---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-infer-tensor-meta-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-infer-tensor-meta-test/deepstream_infer_tensor_meta_test.cpp
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-infer-tensor-meta-test 原始碼解析：output-tensor-meta讀取PGIE原始偵測張量，手動DBSCAN分群產生物件框，SGIE張量手動取最大機率分類結果
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NvDsInferTensorMeta
  - DBSCAN
---

# deepstream-infer-tensor-meta-test 原始碼解析

> 檔案：`deepstream_infer_tensor_meta_test.cpp`（約 748 行）。示範 `output-tensor-meta=TRUE` 屬性：讓 `nvinfer`/`nvinferserver` 不要自動做偵測後處理（NMS/clustering）或分類後處理，而是把**原始輸出張量**掛成 User Meta，交由應用層自行解析——PGIE 的偵測結果需要手動呼叫 DBSCAN 分群，SGIE 的分類結果需要手動找最大機率類別。本篇是理解 `NvDsInferTensorMeta` 資料結構最直接的範例。

## 一、管線拓樸

```
(多路 filesrc→h264parse→nvv4l2decoder) → nvstreammux → pgie(探針A, 在下游queue) → queue
  → sgie1 → queue5 → sgie2 → queue2 → tiler(探針B, sink pad) → queue3
  → nvvideoconvert → queue4 → nvdsosd(探針C) → sink
```

三層推論（1 PGIE + 2 SGIE 串接）+ 三個探針，分工明確：探針A 解析 PGIE 原始張量產生物件框，探針B 解析兩個 SGIE 的分類張量，探針C 單純統計/疊字（與 [[DS800-SRC-01-Test1]] 相同）。

## 二、程式碼功能分類

### 1. `output-tensor-meta=TRUE`——關閉內建後處理

```c
g_object_set (G_OBJECT (pgie), "config-file-path", INFER_PGIE_CONFIG_FILE,
    "output-tensor-meta", TRUE, "batch-size", num_sources, NULL);
g_object_set (G_OBJECT (sgie1), "config-file-path", INFER_SGIE1_CONFIG_FILE,
    "output-tensor-meta", TRUE, "process-mode", 2, NULL);
```
設定此屬性後，`nvinfer` 只負責跑 TensorRT 推論、把原始輸出層資料掛成 `NvDsInferTensorMeta`（`meta_type == NVDSINFER_TENSOR_OUTPUT_META`），**不會**自動產生 `NvDsObjectMeta`（偵測框）或 `NvDsClassifierMeta`（分類標籤）——這兩者本範例改為在探針內手動產生。`nvinferserver` 對應設定在設定檔中寫 `output_control { output_tensor_meta: true }`。詳見 [[DS800-EXT-24-NvDsInference]]（`output-tensor-meta`）。

### 2. PGIE 探針：手動解析偵測張量 + DBSCAN 分群（`pgie_pad_buffer_probe`）

```cpp
NvDsInferParseCustomResnet(outputLayersInfo, networkInfo, detectionParams, objectList);  // 自訂解析函式，把原始張量轉成候選框列表

std::vector<std::vector<NvDsInferObjectDetectionInfo>> perClassObjectList(PGIE_DETECTED_CLASS_NUM);
for (auto &obj : objectList) perClassObjectList[obj.classId].emplace_back(obj);  // 依 class 分組

for (c : perClassObjectList)
  NvDsInferDBScanCluster(m_DBScanHandle.get(), &clusteringParams, objArray, &numObjects);  // 逐類別做 DBSCAN 分群去除重複框
```
這是官方 `nvinfer` 內建在 `output-tensor-meta=FALSE` 時自動完成的整段邏輯（自訂解析函式 → 依類別分組 → DBSCAN 去重），本範例把它搬到應用層手動執行，讓開發者清楚看到 `nvinfer` 內部後處理的完整流程。`NvDsInferParseCustomResnet` 是透過 `extern "C"` 宣告的外部解析函式（符合官方 `nvdsinfer_custom_impl.h` 的解析函式介面），通常由自訂後處理函式庫提供。

### 3. 新舊 streammux 下的座標還原差異

```c
if (*use_new_mux) {
  stream_width = frame_meta->source_frame_width;   // 新版 streammux：讀每路來源的原始解析度
  stream_height = frame_meta->source_frame_height;
} else {
  stream_width = MUXER_OUTPUT_WIDTH;                // 舊版：固定用 muxer 輸出解析度
  stream_height = MUXER_OUTPUT_HEIGHT;
}
rect_params.left = rect.left * stream_width / PGIE_NET_WIDTH;   // 從網路輸入解析度換算回畫面座標
```
由於張量輸出的框座標是相對於**推論網路輸入解析度**（`PGIE_NET_WIDTH/HEIGHT` = 960×544），必須按比例換算回實際畫面解析度；新版 `nvstreammux` 保留每路來源各自的原始解析度資訊（`source_frame_width/height`），而非統一縮放，因此換算基準不同。

### 4. SGIE 探針：手動找最大機率分類（`sgie_pad_buffer_probe`）

```cpp
for (c = 0; c < numClasses; c++) {
  float probability = outputCoverageBuffer[c];
  if (probability > 0.51 && probability > maxProbability) { maxProbability = probability; attrFound = true; ... }
}
switch (meta->unique_id) {
  case sgie1_unique_id: strcpy(label_info->result_label, sgie1_classes_str[...]); break;  // 車廠（20類）
  case sgie2_unique_id: strcpy(label_info->result_label, sgie2_classes_str[...]); break;  // 車型（6類）
}
```
與 PGIE 的複雜 DBSCAN 流程相比，分類器的後處理簡單得多：遍歷輸出層的每個類別機率，取最高且超過門檻（0.51）者。`meta->unique_id` 對應設定檔中的 `gie-unique-id`，用來區分是哪一個 SGIE 的張量（程式碼註解特別提醒：`sgie1_unique_id`/`sgie2_unique_id` 理想上應從設定檔讀取，這裡為求簡潔寫死為常數 2/3，必須與設定檔保持一致）。

### 5. `use_device_mem` 交替測試 Host/Device 記憶體路徑

```c
static guint use_device_mem = 0;
...
if (use_device_mem && meta->out_buf_ptrs_dev[i]) {
  cudaMemcpy(meta->out_buf_ptrs_host[i], meta->out_buf_ptrs_dev[i], ..., cudaMemcpyDeviceToHost);
}
...
use_device_mem = 1 - use_device_mem;  // 每次呼叫後翻轉
```
每次探針呼叫交替測試「直接讀 host 緩衝」與「從 device 緩衝手動 `cudaMemcpy` 回 host」兩種路徑，用意是驗證 `out_buf_ptrs_dev` 這個欄位確實可用（某些情境下框架可能只填 host 緩衝），屬於 SDK 範例常見的自我驗證寫法。

## 三、與其他範例的關係

- `output-tensor-meta`／`input-tensor-meta` 是一組對照：本篇從 `nvinfer` 的輸出端取張量，[[DS800-SRC-17-PreprocessTest]] 則是從輸入端塞張量進 `nvinfer`。
- DBSCAN 分群是 `nvinfer` 內建 `cluster-mode=1` 的標準演算法，參數詳見 [[DS800-EXT-31-NvDsSampleModels]]（偵測模型 `eps`/`min-boxes` 等參數）。

## 相關筆記

- [[DS800-SRC-17-PreprocessTest]]
- [[DS800-EXT-24-NvDsInference]]
- [[DS800-EXT-31-NvDsSampleModels]]
