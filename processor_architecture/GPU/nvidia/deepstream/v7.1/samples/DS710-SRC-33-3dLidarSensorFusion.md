---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-3d-lidar-sensor-fusion
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion/README
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-3d-lidar-sensor-fusion 原始碼解析：ds3d::mixer融合6路攝影機+1路光達資料，CUDA-BEVFusion/V2XFusion多模態3D偵測，Python triton-lmm跨語言推論橋接，ds3d_gles_ensemble_render多視角顯示
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - ds3d
  - SensorFusion
  - BEVFusion
  - V2X
  - MultiModal
---

# deepstream-3d-lidar-sensor-fusion 原始碼解析

> 本系列最後一支、也是技術棧最複雜的範例：**多模態感測器融合 3D 物件偵測**，整合攝影機（最多 6 路）與光達（1 路）資料，用 **CUDA-BEVFusion**（NVIDIA 對 BEVFusion PyTorch 模型的 TensorRT/CUDA 優化移植）或 **V2XFusion**（車對基礎設施通訊場景，1 鏡頭+1 光達、batch-size 4）做 Bird's-Eye-View 3D 偵測，最終以 GLES 多視角畫面同時顯示偵測結果。本篇依 README 架構說明資料流與跨語言推論橋接設計，不深入個別 `.cpp` 檔案（原始碼分散在 `bevfusion/`/`v2xfusion/` 子目錄與 Python 推論模組中）。

## 一、混合式管線拓樸——2D GStreamer 子管線 + ds3d 子管線的橋接

```
攝影機（最多6路）→ 標準 DeepStream 2D pipeline（batchMeta）──┐
                                                             ├─▶ ds3d::mixer（合併成單一 ds3d::datamap）
光達 → ds3d::dataloader（自訂讀取/擷取，可選前處理） ─────────┘
                ↓
        ds3d::datafilter → tritoninferfilter（連接 Python triton-lmm 推論模組）
                ↓
        ds3d::datasink → ds3d_gles_ensemble_render（多視角顯示 3D bbox + 標籤）
```
這是本系列**唯一同時橋接「標準 2D GStreamer batchMeta 管線」與「ds3d 自訂資料管線」兩種異質管線**的範例：攝影機資料沿用一般 DeepStream 2D 推論慣用的 `NvDsBatchMeta` 處理路徑（解碼、批次化），光達資料則走 [[DS710-SRC-30-LidarInferenceApp]]／[[DS710-SRC-32-3dDepthCamera]] 那套 `ds3d::dataloader` 自訂讀取機制；兩條完全不同形態的資料流最終由 **`ds3d::mixer`** 元件合併成單一 `ds3d::datamap`，再送進統一的推論/渲染後段。

## 二、程式碼功能分類

### 1. `tritoninferfilter`——跨語言（C++ GStreamer ↔ Python 推論）的橋接層

README 說明：CUDA-BEVFusion 原始模型被拆解成多個子模型（chunked），為了快速整合，NVIDIA 實作了一個 **`triton-lmm`**（看似 "lidar multi-modal" 或 "lightweight model manager" 的簡稱）Python 推論模組，可簡單整合任何 Python 式推論模型；`ds3d::datafilter`→`tritoninferfilter` 負責把 C++/GStreamer 世界的 `ds3d::datamap` 與這個 Python 推論服務（透過 Triton Inference Server 承載）連接起來。這代表：**模型的實際推論邏輯（含多模型串接的複雜前後處理）完全以 Python 編寫**，C++ 端的 DeepStream 管線只需要透過標準 Triton client 協定（CAPI 或 gRPC）呼叫，不需要自行在 C++ 中重新實作 BEVFusion 的多階段推論流程——這是「用 Triton 作為語言無關的推論服務層」把複雜的研究型模型快速導入生產管線的典型做法。

### 2. 兩種感測器融合情境的規模差異

| | 攝影機路數 | 光達路數 | Batch Size | 模型 |
|---|---|---|---|---|
| (a) BEVFusion | 6 | 1 | - | CUDA-BEVFusion（TensorRT+CUDA 優化） |
| (b) V2XFusion | 1 | 1 | 4 | V2XFusion |

BEVFusion 情境模擬**自駕車等級的全周環景感知**（6 鏡頭涵蓋車身四周＋1 光達），對運算資源需求極高（README 明確要求 GPU compute capability 8.0 以上才能跑 tritonserver 承載的 BEVFusion 模型，但 DS3D 管線本身可在任意 x86/Jetson 平台執行，說明運算瓶頸在模型推論端，不在 DeepStream 管線本身）；V2XFusion 情境模擬**車路協同（Vehicle-to-Everything）路側感測器場景**，規模小很多（1+1 路），但以 batch-size 4 處理，暗示該場景可能同時處理多個時間窗口或多個感測器組合的批次推論。

### 3. 容器化／腳本化的完整部署流程

README 提供一整套 Docker 腳本鏈：`docker_build_bevfusion_image.sh`（在 `deepstream-triton` 基礎映像上建置 BEVFusion 專屬映像）→ `docker_run_generate_trt_engine_models.sh`（下載模型 chunk、用 `trtexec` 轉換 ONNX 為 INT8 TensorRT engine）→ `docker_run_triton_server_bevfusion.sh`（啟動承載 `triton-lmm` 的 Triton 伺服器）→ `docker_run_ds3d_sensor_fusion_bevfusion_pipeline.sh`（啟動 DS3D 管線本體，並自動檢查/下載測試資料集 nuScenes 子集）。這套「容器化模型建置＋獨立容器啟動推論伺服器＋獨立管線容器連線」的三段式部署，是因應**模型本身運算需求（GPU 8.0+）與管線執行環境（任意平台）解耦**而設計的架構，讓使用者可以把運算最吃重的模型服務集中部署在高階 GPU 機器上，DS3D 管線端則可以靈活部署在不同硬體。

### 4. gRPC 遠端推論的跨機器部署（`config_triton_bev_fusion_infer_grpc.pbtxt`）

README 提醒：若 `tritonserver` 運行在與管線不同的機器上，需修改 gRPC 設定檔的 `url` 指向 tritonserver 實際的 IP（而非 `localhost:8001`），並關閉 `enable_cuda_buffer_sharing`（跨機器自然無法共享同一張 GPU 的記憶體位址，CUDA buffer sharing 只在同機內有意義）——這與 [[DS710-SRC-30-LidarInferenceApp]] 的 Triton CAPI（本機／共享記憶體更佳效能）vs gRPC（跨機器/跨容器部署彈性）取捨完全一致，佐證 Triton CAPI/gRPC 雙模式是整個 DS3D 系列在處理大型/研究型模型時反覆出現的部署策略。

### 5. 3D bbox 疊加於多視角影像（`with_label` 設定變體）

README 提供兩種設定檔變體：一種把 3D bbox 投影疊加在光達點雲上（預設），另一種改為「不投影光達資料、只把 3D bbox 和標籤疊加到各路攝影機影像上」（`ds3d_lidar_plus_multi_cam_bev_fusion_with_label.yaml`）——讓使用者可依偵錯或展示需求選擇點雲視角或多鏡頭影像視角來檢視同一組融合偵測結果。

## 三、與其他範例的關係

- `ds3d::dataloader`/`datafilter`/`datarender` 三段式架構的最複雜實例，基礎概念同 [[DS710-SRC-30-LidarInferenceApp]]、[[DS710-SRC-32-3dDepthCamera]]。
- Triton CAPI（本機共享記憶體）vs gRPC（跨機器部署）取捨與 [[DS710-SRC-30-LidarInferenceApp]]、[[DS800-EXT-37-NvDsTriton]] 一致。
- 標準 2D `NvDsBatchMeta` 管線與自訂資料型態管線的橋接手法，是本系列對「如何把研究型多模態模型導入生產 DeepStream pipeline」給出的最完整範例。

## 相關筆記

- [[DS710-SRC-30-LidarInferenceApp]]
- [[DS710-SRC-32-3dDepthCamera]]
- [[DS800-EXT-37-NvDsTriton]]
