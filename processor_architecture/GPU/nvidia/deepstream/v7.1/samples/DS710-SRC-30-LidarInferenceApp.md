---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-lidar-inference-app
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-lidar-inference-app/deepstream_lidar_infer_main.cpp
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-lidar-inference-app 原始碼解析：ds3d::dataloader/datafilter/datarender三段式自訂函式庫管線，PointPillars光達3D偵測，Triton CAPI/gRPC雙模式，DsLidarInferAppContext RAII包裝
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - ds3d
  - Lidar
  - PointPillars
  - Triton
---

# deepstream-lidar-inference-app 原始碼解析

> 檔案：`deepstream_lidar_infer_main.cpp`（約 13.8KB）＋ `deepstream_lidar_infer_context.hpp`（約 6.2KB）＋ `custom_preprocess_impl/`（含 `cuda_lidar_normalize.cu` CUDA 前處理）＋ `custom_postprocess_impl/`（`lidar_postprocess.cpp`，偵測結果後處理）＋ `tritonserver/models/pointpillars/config.pbtxt`。這是本系列**唯一處理光達（LiDAR）點雲 3D 物件偵測**的範例，使用 **PointPillars**（[arXiv:1812.05784](https://arxiv.org/abs/1812.05784)）模型架構，透過 Triton Inference Server 推論，並可將 3D bounding box 以 GLES 渲染或存檔輸出。架構延續 [[DS710-SRC-22-CanOrientationApp]] 的 `ds3d` C++ Context 封裝風格，但進一步發展成**三段式、各自可外接自訂函式庫的資料流水線**。

## 一、三段式 `ds3d` 管線：dataloader → datafilter → datarender

```
ds3d::dataloader (lidarsource, 讀取點雲檔案) → GstAppsrc
    → nvds3dfilter (ds3d::datafilter, 載入 lidar_triton_infer 自訂推論邏輯) → GstAppsink
    → ds3d::datarender (GLES 3D 渲染 或 存檔)
```
README 說明三種元件型別各自的建立機制：
- `ds3d::dataloader`：由 `NvDs3D_CreateDataLoaderSrc` API 顯式建立，內部依 YAML 設定的 `custom_lib_path`／`custom_create_function` 動態載入指定函式庫並建構實例，同時建立 `GstAppsrc` 接手管理該 dataloader 的資料流（可由 gst-pipeline 自動啟動，或由應用層呼叫 `dataloader->start()` 手動啟動）。
- `ds3d::datarender`：由 `NvDs3D_CreateDataRenderSink` API 建立，機制對稱，搭配 `GstAppsink`。
- `ds3d::datafilter`：**透過標準 DeepStream GStreamer 外掛 `nvds3dfilter`** 載入（而非獨立 API），以 `gst_element_set_state(GST_STATE_READY)` 觸發載入時機，外掛的 `config-content`／`config-file` 屬性二擇一指定 YAML 設定。

三者的「資料格式協商」靠 YAML 設定的 `in_caps`/`out_caps` 欄位對應到 GStreamer 的 `sink_caps`/`src_caps`，讓完全自訂的資料載入/推論/渲染邏輯仍能嵌入標準 GStreamer caps 協商機制。這種「核心流程用設定檔描述、每一段都是外接自訂函式庫」的架構比 [[DS710-SRC-22-CanOrientationApp]] 的單一 `customlib` 更進一步模組化：三段各自獨立可替換，使用者可以只換 dataloader（改讀不同感測器格式）而不動 datafilter/datarender。

## 二、程式碼功能分類

### 1. `DsLidarInferAppContext`——RAII 包裝 GStreamer pipeline 生命週期

```cpp
class DsLidarInferAppContext {
  ErrCode init(const std::string& name);       // 建立 pipeline + bus + bus watch
  DsLidarInferAppContext& add(const gst::ElePtr& ele);  // 流式介面（fluent API）新增元件
  ErrCode play();  virtual ErrCode stop();      // 狀態切換，stop() 內逐一檢查每個已加入元件的狀態轉換結果
  bool isRunning(size_t timeout = 0);
  void runMainLoop(); void quitMainLoop();
  virtual void deinit();                        // 解構時自動呼叫，釋放 bus watch/pipeline/element 清單
private:
  virtual bool busCall(GstMessage* msg) = 0;    // 純虛擬函式，由衍生類別實作訊息處理邏輯
  static gboolean sBusCall(GstBus*, GstMessage*, gpointer data);  // C callback → C++ 虛擬函式轉接
};
```
這是 C++ 風格的 GStreamer pipeline 基礎類別，與其他範例在 `main()` 內直接操作 `GstElement*`/`GMainLoop*` 不同，本範例把 pipeline 生命週期（建立／加入元件／播放／停止／解構）封裝成一個可繼承的基礎類別：`add()` 回傳 `*this` 支援鏈式呼叫（fluent interface），`busCall()` 是純虛擬函式，強制衍生類別（`DsLidarInferAppContext` 的實際應用子類別）實作自己的匯流排訊息處理邏輯；`sBusCall` 靜態函式則是 C API callback（`gst_bus_add_watch` 要求的函式簽名）轉接到 C++ 虛擬函式呼叫的標準樣板（`static_cast<DsLidarInferAppContext*>(data)` 還原物件指標）。`stop()` 函式特別周到：先嘗試整條 pipeline 轉 `GST_STATE_NULL`，再逐一確認每個手動加入的元件（`_elementList`）也確實轉換完成，避免有元件卡在中介狀態。

### 2. CUDA 自訂前處理（`cuda_lidar_normalize.cu`）

`custom_preprocess_impl/` 目錄下的 CUDA 原始碼負責點雲資料正規化（PointPillars 模型輸入前的標準前處理步驟，將點雲座標/強度值正規化到模型預期的數值範圍），直接以 `.cu` 檔案形式編寫 CUDA kernel，而非透過高階框架——這與 [[DS710-SRC-18-InferTensorMetaTest]] 的「關閉 nvinfer 內建後處理、改手動處理張量」設計精神一致，都是因應非標準資料型態（點雲 vs 一般影像）而需要繞開 DeepStream 標準元件、自行實作 GPU 運算的案例。

### 3. Triton CAPI vs gRPC 雙推論模式（`triton_mode_CAPI.txt`／`triton_mode_GRPC.txt`）

- **CAPI 原生模式**：Triton 推論邏輯以函式庫形式直接連結進同一行程，效能較佳，適合單機部署。
- **gRPC 遠端模式**：DeepStream 端與 Triton 模型伺服器可分別部署在不同容器甚至不同機器上，透過 gRPC 通訊，犧牲一些效能換取部署彈性（模型服務可獨立擴充/更新，不需要重新編譯/部署 DeepStream 應用程式本身）。

這與 [[DS800-EXT-37-NvDsTriton]] 的 `nvinferserver` 遠端/本地雙模式概念一致，但本範例是在更底層的 `ds3d::datafilter` 層級選擇 Triton 連線方式，而非標準 `nvinferserver` 元件屬性。

### 4. GPU/CPU 記憶體自動相容（`mem_type: gpu`／`cpu`）

README「Performance」一節說明 `lidarsource`（dataloader）、`lidar_triton_infer`（datafilter）、`lidar_render`（datarender）三段都能自動偵測並支援 CPU 或 GPU 記憶體的點雲 frame，設定檔以 `mem_type: gpu`／`gpu_id: 0` 啟用全管線 GPU 緩衝區共享（避免 Host↔Device 複製），是效能調校的關鍵設定。

## 三、與其他範例的關係

- `ds3d` Context／customlib 封裝風格的進一步發展（三段式可替換架構）對照 [[DS710-SRC-22-CanOrientationApp]]。
- 繞過標準後處理、自行處理張量輸出的設計精神同 [[DS710-SRC-18-InferTensorMetaTest]]。
- Triton CAPI/gRPC 雙模式與 [[DS800-EXT-37-NvDsTriton]] 的 `nvinferserver` 本地/遠端切換概念一致。

## 相關筆記

- [[DS710-SRC-22-CanOrientationApp]]
- [[DS710-SRC-18-InferTensorMetaTest]]
- [[DS800-EXT-37-NvDsTriton]]
