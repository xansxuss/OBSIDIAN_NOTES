---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-3d-action-recognition
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-3d-action-recognition/deepstream_3d_action_recognition.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-3d-action-recognition 原始碼解析：nvdspreprocess載入自訂時序批次lib(NCDHW/NSHW)餵3D/2D TAO動作辨識模型，從GstNvDsPreProcessBatchMeta的roi_vector讀NvDsInferTensorMeta手動argmax分類。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - ActionRecognition
  - nvdspreprocess
  - TAO
  - SequenceBatching
---

# deepstream-3d-action-recognition 原始碼解析

> 檔案：`deepstream_3d_action_recognition.cpp`（約 22.5KB）＋ `deepstream_action_config_parse.cpp`＋ `deepstream_action.h`＋ `custom_sequence_preprocess/`。示範**序列（時序）式的 3D/2D 動作辨識模型**推論管線，使用 NVIDIA TAO Toolkit 預訓練的 `ActionRecognitionNet`（ResNet18 骨幹，可辨識 `push`/`fall_floor`/`walk`/`run`/`ride_bike` 五類動作）。核心重點不在推論本身，而在 **`nvdspreprocess` 如何把連續多幀影像組成一個「時序批次」張量**餵給 3D 卷積模型。

相關筆記：[[DS640-SRC-17-PreprocessTest]]、[[DS640-SRC-18-InferTensorMetaTest]]、[[DS640-SRC-30-LidarInferenceApp]]

## 一、管線拓樸

```
src_bin → nvstreammux → nvdspreprocess(載入 custom_sequence_preprocess lib) → nvinfer/nvinferserver → nvtiler → nvosd → display
```
與 [[DS640-SRC-17-PreprocessTest]] 的 `nvdspreprocess` 用途類似，但本範例的 `custom_sequence_preprocess` 函式庫做的是**時間維度的批次化**（temporal sequence batching）而非單純的空間 ROI 裁切縮放：對每個 ROI，持續累積連續 N 幀畫面，湊滿一個時序窗口後才打包成一個張量送去推論。

## 二、程式碼功能分類

### 1. 3D 模型 NCDHW vs 2D 模型 NSHW 的雙模型輸入形狀

- **3D 模型**：輸入形狀 `N(批次)-C(通道)-D(深度/時序長度)-H(高)-W(寬)`，用真正的 3D 卷積處理一段連續影格；
- **2D 模型**：輸入形狀 `N-S(通道×深度攤平)-H-W`，把時序維度攤平進通道維度，改用一般 2D 卷積處理——是用較輕量的 2D 卷積網路模擬時序資訊的常見折衷手法。

### 2. `GstNvDsPreProcessBatchMeta`→`roi_vector`→`NvDsInferTensorMeta` 的巢狀 Meta 走訪

```cpp
for (l_user_meta ...) {
  if (user_meta->base_meta.meta_type == NVDS_PREPROCESS_BATCH_META) {
    for (auto &roi_meta : preprocess_batchmeta->roi_vector) {
      for (l_user = roi_meta.roi_user_meta_list; ...) {
        if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
```
這條走訪路徑與 [[DS640-SRC-17-PreprocessTest]] 完全一致，佐證 `nvdspreprocess` 系列範例共用同一套巢狀 Meta 結構慣例。

### 3. 手動 Argmax 分類（繞過 `nvinfer` 內建分類後處理）

```cpp
gfloat max_prob = 0; gint class_id = 0;
gfloat *buffer = (gfloat *)tensor_meta->out_buf_ptrs_host[0];
for (size_t i = 0; i < tensor_meta->output_layers_info[0].inferDims.d[0]; i++) {
  if (buffer[i] > max_prob) { max_prob = buffer[i]; class_id = i; }
}
```
與 [[DS640-SRC-18-InferTensorMetaTest]] 在 `output-tensor-meta=TRUE` 模式下手動解析分類結果的做法一致：只要 `nvinfer` 設定為輸出原始張量，應用層就必須自行實作對應的解碼邏輯。

### 4. 同時支援 `NvDsClassifierMeta` 路徑（啟用內建分類後處理時）

程式碼同時保留了「`nvinfer` 啟用內建分類後處理」的走訪分支，與手動 argmax 分支並存，疊字顯示時統一標示 `"3D: AR - <label>"`／`"2D: AR - <label>"` 前綴區分模型種類。

### 5. Triton CAPI／gRPC 雙模式切換

切換到 Triton 推論時需改用 `triton-infer-config` 設定鍵，且 3D 模型需先用 TensorRT 跑過一次產生 `.engine` 檔，再由軟連結指向該引擎檔供 Triton 伺服器載入。

## 三、與其他範例的關係

- `nvdspreprocess` 巢狀 Meta 走訪路徑與時序批次設計精神對照 [[DS640-SRC-17-PreprocessTest]]。
- 手動張量解析（關閉內建後處理）的設計脈絡同 [[DS640-SRC-18-InferTensorMetaTest]]。
- Triton CAPI/gRPC 雙模式見 [[DS640-SRC-30-LidarInferenceApp]]。

## 相關筆記

- [[DS640-SRC-17-PreprocessTest]]
- [[DS640-SRC-18-InferTensorMetaTest]]
- [[DS640-SRC-30-LidarInferenceApp]]
