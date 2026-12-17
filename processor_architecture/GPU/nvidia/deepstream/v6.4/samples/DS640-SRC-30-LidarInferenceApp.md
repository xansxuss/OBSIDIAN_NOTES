---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-lidar-inference-app
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-lidar-inference-app/deepstream_lidar_infer_main.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-lidar-inference-app 原始碼解析：ds3d::dataloader/datafilter/datarender三段式自訂函式庫管線，PointPillars光達3D偵測，Triton CAPI/gRPC雙模式，DsLidarInferAppContext RAII包裝。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - ds3d
  - Lidar
  - PointPillars
  - Triton
---

# deepstream-lidar-inference-app 原始碼解析

> 檔案：`deepstream_lidar_infer_main.cpp`（約 13.8KB）＋ `deepstream_lidar_infer_context.hpp`（約 6.2KB）＋ `custom_preprocess_impl/`（含 `cuda_lidar_normalize.cu` CUDA 前處理）＋ `custom_postprocess_impl/`（`lidar_postprocess.cpp`）＋ `tritonserver/models/pointpillars/config.pbtxt`。這是本系列**唯一處理光達（LiDAR）點雲 3D 物件偵測**的範例，使用 **PointPillars**（[arXiv:1812.05784](https://arxiv.org/abs/1812.05784)）模型架構，透過 Triton Inference Server 推論。架構延續 [[DS640-SRC-22-CanOrientationApp]] 的 `ds3d` C++ Context 封裝風格，但進一步發展成**三段式、各自可外接自訂函式庫的資料流水線**。

相關筆記：[[DS640-SRC-22-CanOrientationApp]]、[[DS640-SRC-18-InferTensorMetaTest]]

## 一、三段式 `ds3d` 管線：dataloader → datafilter → datarender

```
ds3d::dataloader (lidarsource, 讀取點雲檔案) → GstAppsrc
    → nvds3dfilter (ds3d::datafilter, 載入 lidar_triton_infer 自訂推論邏輯) → GstAppsink
    → ds3d::datarender (GLES 3D 渲染 或 存檔)
```
三種元件型別各自的建立機制：`ds3d::dataloader` 由 `NvDs3D_CreateDataLoaderSrc` API 顯式建立，依 YAML 設定的 `custom_lib_path`／`custom_create_function` 動態載入指定函式庫；`ds3d::datarender` 機制對稱；`ds3d::datafilter` 透過標準 DeepStream GStreamer 外掛 `nvds3dfilter` 載入。三段各自獨立可替換，使用者可以只換 dataloader（改讀不同感測器格式）而不動 datafilter/datarender。

## 二、程式碼功能分類

### 1. `DsLidarInferAppContext`——RAII 包裝 GStreamer pipeline 生命週期

```cpp
class DsLidarInferAppContext {
  ErrCode init(const std::string& name);
  DsLidarInferAppContext& add(const gst::ElePtr& ele);  // 流式介面（fluent API）
  ErrCode play();  virtual ErrCode stop();
  virtual void deinit();
private:
  virtual bool busCall(GstMessage* msg) = 0;
};
```
把 pipeline 生命週期封裝成一個可繼承的基礎類別：`add()` 回傳 `*this` 支援鏈式呼叫，`busCall()` 是純虛擬函式，強制衍生類別實作自己的匯流排訊息處理邏輯。

### 2. CUDA 自訂前處理（`cuda_lidar_normalize.cu`）

`custom_preprocess_impl/` 目錄下的 CUDA 原始碼負責點雲資料正規化（PointPillars 模型輸入前的標準前處理步驟）——與 [[DS640-SRC-18-InferTensorMetaTest]] 的「關閉 nvinfer 內建後處理、改手動處理張量」設計精神一致，都是因應非標準資料型態而需要繞開 DeepStream 標準元件、自行實作 GPU 運算的案例。

### 3. Triton CAPI vs gRPC 雙推論模式

- **CAPI 原生模式**：Triton 推論邏輯以函式庫形式直接連結進同一行程，效能較佳。
- **gRPC 遠端模式**：DeepStream 端與 Triton 模型伺服器可分別部署在不同容器甚至不同機器上。

### 4. GPU/CPU 記憶體自動相容（`mem_type: gpu`／`cpu`）

`lidarsource`、`lidar_triton_infer`、`lidar_render` 三段都能自動偵測並支援 CPU 或 GPU 記憶體的點雲 frame，設定檔以 `mem_type: gpu`／`gpu_id: 0` 啟用全管線 GPU 緩衝區共享。

## 三、與其他範例的關係

- `ds3d` Context／customlib 封裝風格的進一步發展對照 [[DS640-SRC-22-CanOrientationApp]]。
- 繞過標準後處理、自行處理張量輸出的設計精神同 [[DS640-SRC-18-InferTensorMetaTest]]。

## 相關筆記

- [[DS640-SRC-22-CanOrientationApp]]
- [[DS640-SRC-18-InferTensorMetaTest]]
