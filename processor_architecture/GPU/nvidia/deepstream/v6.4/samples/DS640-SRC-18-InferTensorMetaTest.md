---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-infer-tensor-meta-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-infer-tensor-meta-test/deepstream_infer_tensor_meta_test.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-infer-tensor-meta-test 原始碼解析：output-tensor-meta讀取PGIE原始偵測張量，手動DBSCAN分群產生物件框，SGIE張量手動取最大機率分類結果。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - NvDsInferTensorMeta
  - DBSCAN
---

# deepstream-infer-tensor-meta-test 原始碼解析

> 檔案：`deepstream_infer_tensor_meta_test.cpp`（約 748 行）。示範 `output-tensor-meta=TRUE` 屬性：讓 `nvinfer`/`nvinferserver` 不要自動做偵測後處理（NMS/clustering）或分類後處理，而是把**原始輸出張量**掛成 User Meta，交由應用層自行解析——PGIE 的偵測結果需要手動呼叫 DBSCAN 分群，SGIE 的分類結果需要手動找最大機率類別。

相關筆記：[[DS640-SRC-01-Test1]]、[[DS640-SRC-17-PreprocessTest]]

## 一、管線拓樸

```
(多路 filesrc→h264parse→nvv4l2decoder) → nvstreammux → pgie(探針A, 在下游queue) → queue
  → sgie1 → queue5 → sgie2 → queue2 → tiler(探針B, sink pad) → queue3
  → nvvideoconvert → queue4 → nvdsosd(探針C) → sink
```

三層推論（1 PGIE + 2 SGIE 串接）+ 三個探針，分工明確：探針A 解析 PGIE 原始張量產生物件框，探針B 解析兩個 SGIE 的分類張量，探針C 單純統計/疊字（與 [[DS640-SRC-01-Test1]] 相同）。

## 二、程式碼功能分類

### 1. `output-tensor-meta=TRUE`——關閉內建後處理

```c
g_object_set (G_OBJECT (pgie), "config-file-path", INFER_PGIE_CONFIG_FILE,
    "output-tensor-meta", TRUE, "batch-size", num_sources, NULL);
```
設定此屬性後，`nvinfer` 只負責跑 TensorRT 推論、把原始輸出層資料掛成 `NvDsInferTensorMeta`，**不會**自動產生偵測框或分類標籤——這兩者本範例改為在探針內手動產生。

### 2. PGIE 探針：手動解析偵測張量 + DBSCAN 分群

```cpp
NvDsInferParseCustomResnet(outputLayersInfo, networkInfo, detectionParams, objectList);
std::vector<std::vector<NvDsInferObjectDetectionInfo>> perClassObjectList(PGIE_DETECTED_CLASS_NUM);
for (auto &obj : objectList) perClassObjectList[obj.classId].emplace_back(obj);
for (c : perClassObjectList)
  NvDsInferDBScanCluster(m_DBScanHandle.get(), &clusteringParams, objArray, &numObjects);
```
這是官方 `nvinfer` 內建在 `output-tensor-meta=FALSE` 時自動完成的整段邏輯（自訂解析函式 → 依類別分組 → DBSCAN 去重），本範例把它搬到應用層手動執行。

### 3. 新舊 streammux 下的座標還原差異

```c
if (*use_new_mux) {
  stream_width = frame_meta->source_frame_width;
} else {
  stream_width = MUXER_OUTPUT_WIDTH;
}
rect_params.left = rect.left * stream_width / PGIE_NET_WIDTH;
```
張量輸出的框座標相對於**推論網路輸入解析度**，必須按比例換算回實際畫面解析度；新版 `nvstreammux` 保留每路來源各自的原始解析度資訊，因此換算基準不同。

### 4. SGIE 探針：手動找最大機率分類

```cpp
for (c = 0; c < numClasses; c++) {
  float probability = outputCoverageBuffer[c];
  if (probability > 0.51 && probability > maxProbability) { maxProbability = probability; attrFound = true; ... }
}
```
遍歷輸出層的每個類別機率，取最高且超過門檻（0.51）者。`meta->unique_id` 對應設定檔中的 `gie-unique-id`，用來區分是哪一個 SGIE 的張量。

### 5. `use_device_mem` 交替測試 Host/Device 記憶體路徑

每次探針呼叫交替測試「直接讀 host 緩衝」與「從 device 緩衝手動 `cudaMemcpy` 回 host」兩種路徑，用意是驗證 `out_buf_ptrs_dev` 這個欄位確實可用。

## 三、與其他範例的關係

- `output-tensor-meta`／`input-tensor-meta` 是一組對照：本篇從 `nvinfer` 的輸出端取張量，[[DS640-SRC-17-PreprocessTest]] 則是從輸入端塞張量進 `nvinfer`。
- DBSCAN 分群是 `nvinfer` 內建 `cluster-mode=1` 的標準演算法。

## 相關筆記

- [[DS640-SRC-17-PreprocessTest]]
- [[DS640-SRC-01-Test1]]
