---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-3d-action-recognition
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-3d-action-recognition/deepstream_3d_action_recognition.cpp
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-3d-action-recognition 原始碼解析：nvdspreprocess載入自訂時序批次lib(NCDHW/NSHW)餵3D/2D TAO動作辨識模型，從GstNvDsPreProcessBatchMeta的roi_vector讀NvDsInferTensorMeta手動argmax分類
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - ActionRecognition
  - nvdspreprocess
  - TAO
  - SequenceBatching
---

# deepstream-3d-action-recognition 原始碼解析

> 檔案：`deepstream_3d_action_recognition.cpp`（約 22.5KB）＋ `deepstream_action_config_parse.cpp`（約 6.3KB）＋ `deepstream_action.h`（約 4.3KB）＋ `custom_sequence_preprocess/`（自訂時序批次前處理函式庫原始碼）。示範**序列（時序）式的 3D/2D 動作辨識模型**推論管線，使用 NVIDIA TAO Toolkit 預訓練的 `ActionRecognitionNet`（ResNet18 骨幹，可辨識 `push`/`fall_floor`/`walk`/`run`/`ride_bike` 五類動作）。核心重點不在推論本身，而在 **`nvdspreprocess` 如何把連續多幀影像組成一個「時序批次」張量**餵給 3D 卷積模型。

## 一、管線拓樸

```
src_bin → nvstreammux → nvdspreprocess(載入 custom_sequence_preprocess lib) → nvinfer/nvinferserver → nvtiler → nvosd → display
```
與 [[DS800-SRC-17-PreprocessTest]] 的 `nvdspreprocess` 用途類似（都是把標準 batch meta 轉換成模型需要的客製化張量），但本範例的 `custom_sequence_preprocess` 函式庫做的是**時間維度的批次化**（temporal sequence batching）而非單純的空間 ROI 裁切縮放：對每個 ROI，持續累積連續 N 幀畫面，湊滿一個時序窗口後才打包成一個張量送去推論，而非每一幀都送一次。

## 二、程式碼功能分類

### 1. 3D 模型 NCDHW vs 2D 模型 NSHW 的雙模型輸入形狀

```cpp
/** 3D model input NCDHW has 5 dims; 2D model input NSHW has 4 dims */
```
- **3D 模型**：輸入形狀 `N(批次)-C(通道)-D(深度/時序長度)-H(高)-W(寬)`，用真正的 3D 卷積（跨時間維度卷積）處理一段連續影格；
- **2D 模型**：輸入形狀 `N-S(通道×深度攤平)-H-W`，把時序維度「攤平（reshape）」進通道維度，改用一般 2D 卷積處理——這是用較輕量的 2D 卷積網路模擬時序資訊的常見折衷手法（犧牲一些時序建模能力換取更低的運算量）。README 提供兩組獨立設定檔（`config_preprocess_3d_custom.txt`/`config_preprocess_2d_custom.txt`，`config_infer_primary_3d_action.txt`/`config_infer_primary_2d_action.txt`）讓使用者可任意切換 3D/2D 模型，佐證 `nvdspreprocess` 自訂函式庫必須依設定動態決定輸出張量的形狀打包方式。

### 2. `GstNvDsPreProcessBatchMeta`→`roi_vector`→`NvDsInferTensorMeta` 的巢狀 Meta 走訪

```cpp
for (l_user_meta ...) {
  if (user_meta->base_meta.meta_type == NVDS_PREPROCESS_BATCH_META) {
    GstNvDsPreProcessBatchMeta *preprocess_batchmeta = ...;
    for (auto &roi_meta : preprocess_batchmeta->roi_vector) {
      for (l_user = roi_meta.roi_user_meta_list; ...) {
        if (user_meta->base_meta.meta_type == NVDSINFER_TENSOR_OUTPUT_META) {
          NvDsInferTensorMeta *tensor_meta = ...;
```
這條走訪路徑與 [[DS800-SRC-17-PreprocessTest]] 完全一致（`NVDS_PREPROCESS_BATCH_META`→逐一 `roi_vector`→`roi_user_meta_list`→`NVDSINFER_TENSOR_OUTPUT_META`），佐證 `nvdspreprocess` 系列範例共用同一套巢狀 Meta 結構慣例：batch 層的前處理 meta 底下掛著每個 ROI 各自的張量輸出 meta，而非像標準 `nvinfer` 那樣直接掛在 frame 層級。

### 3. 手動 Argmax 分類（繞過 `nvinfer` 內建分類後處理）

```cpp
gfloat max_prob = 0; gint class_id = 0;
gfloat *buffer = (gfloat *)tensor_meta->out_buf_ptrs_host[0];
for (size_t i = 0; i < tensor_meta->output_layers_info[0].inferDims.d[0]; i++) {
  if (buffer[i] > max_prob) { max_prob = buffer[i]; class_id = i; }
}
const gchar *label = (class_id < MAX_CLASS_LEN) ? kActioClasseLabels[class_id] : "";
```
這是標準的「取最大機率值對應的類別索引」手寫 argmax（未用 `std::max_element` 等標準函式庫寫法，直接線性掃描比較），直接讀取模型輸出層的機率向量（`out_buf_ptrs_host[0]`）逐一比較——與 [[DS800-SRC-18-InferTensorMetaTest]] 在 `output-tensor-meta=TRUE` 模式下手動解析分類結果的做法一致，說明只要 `nvinfer` 設定為輸出原始張量（不啟用內建後處理），應用層就必須自行實作對應的解碼邏輯，本範例與 Test18 共用「關閉內建後處理→手動 argmax/DBSCAN」這條設計脈絡,只是本範例的任務是簡單的單標籤分類而非物件偵測框聚類。

### 4. 同時支援 `NvDsClassifierMeta` 路徑（啟用內建分類後處理時）

```cpp
for (l_classifier = roi_meta.classifier_meta_list; ...) {
  NvDsClassifierMeta *classifier_meta = ...;
  for (l_label = classifier_meta->label_info_list; ...) {
    NvDsLabelInfo *label_info = (NvDsLabelInfo *)l_label->data;
    snprintf(txt_params->display_text, ..., "%s: %s", model_dims.c_str(), label_info->result_label);
```
程式碼同時保留了「`nvinfer` 啟用內建分類後處理（產生標準 `NvDsClassifierMeta`/`NvDsLabelInfo`）」的走訪分支，與上一條手動 argmax 分支並存——這代表本範例的設定檔可能依推論元件設定（`nvinfer` 的 `network-type`/`classifier-threshold` 等）選擇要不要讓 DeepStream 的標準分類後處理介入，應用程式碼對兩種情境都做了相容處理，疊字顯示時統一標示 `"3D: AR - <label>"`／`"2D: AR - <label>"` 前綴區分模型種類。

### 5. Triton CAPI／gRPC 雙模式切換（與一般 `nvinferserver` 用法相同）

README 說明切換到 Triton 推論時需改用 `triton-infer-config` 設定鍵而非 `infer-config`，且 3D 模型需先用 TensorRT 跑過一次產生 `.engine` 檔，再由 `triton_model_repo/resnet18_3d_rgb/1/resnet18_3d_rgb.engine` 軟連結指向該引擎檔供 Triton 伺服器載入——這種「先用原生 TensorRT 產生引擎、再提供給 Triton CAPI 後端使用」的流程與 [[DS800-EXT-37-NvDsTriton]] 的本地 CAPI 模式用法一致。

## 三、與其他範例的關係

- `nvdspreprocess` 巢狀 Meta 走訪路徑與時序批次設計精神對照 [[DS800-SRC-17-PreprocessTest]]。
- 手動張量解析（關閉內建後處理）的設計脈絡同 [[DS800-SRC-18-InferTensorMetaTest]]。
- Triton CAPI/gRPC 雙模式見 [[DS800-EXT-37-NvDsTriton]]、[[DS800-SRC-30-LidarInferenceApp]]。

## 相關筆記

- [[DS800-SRC-17-PreprocessTest]]
- [[DS800-SRC-18-InferTensorMetaTest]]
- [[DS800-SRC-30-LidarInferenceApp]]
- [[DS800-EXT-37-NvDsTriton]]
