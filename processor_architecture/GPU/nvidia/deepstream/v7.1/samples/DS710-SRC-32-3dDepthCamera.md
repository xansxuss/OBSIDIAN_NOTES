---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-3d-depth-camera
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-3d-depth-camera/deepstream_3d_depth_camera_main.cpp
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-3d-depth-camera 原始碼解析：Intel RealSense D435深度相機ds3d dataloader/datafilter/datarender管線，深度轉3D點雲(depth2point)與GLES點雲渲染，GuardDataMap型別安全資料存取
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - ds3d
  - RealSense
  - DepthCamera
  - PointCloud
---

# deepstream-3d-depth-camera 原始碼解析

> 設定檔驅動的 `ds3d` 系列範例（架構同 [[DS710-SRC-30-LidarInferenceApp]]），使用 **Intel RealSense D435** 深度相機，示範深度（depth）＋彩色（color）畫面擷取、對齊、轉換成 3D 點雲，並以 GLES 即時渲染。README 提供兩條管線：(a) 2D 深度/彩色疊圖渲染，(b) 深度轉 3D 點雲再渲染。

## 一、兩條管線拓樸

```
(a) 2D 深度渲染：
    realsense_dataloader(擷取深度+彩色) → depth-render(GLES 同視窗顯示深度+彩色)

(b) 3D 點雲渲染：
    realsense_dataloader(擷取深度+彩色) → point2cloud_datafilter(深度+彩色對齊，轉 XYZ 點雲) → point-render(GLES 點雲渲染)
```
兩條管線共用同一個 `realsense_dataloader`（`custom_lib_path: libnvds_3d_dataloader_realsense.so`／`custom_create_function: createRealsenseDataloader`），差異只在下游：(a) 直接把深度/彩色畫面送進 2D 疊圖渲染器（`libnvds_3d_gl_datarender.so`／`createDepthStreamDataRender`）；(b) 多插入一段 `datafilter`（`libnvds_3d_depth2point_datafilter.so`／`createDepth2PointFilter`）把深度圖轉換成真正的 3D 座標點雲，再交給點雲渲染器（`createPointCloudDataRender`）。三段式 `ds3d::dataloader`→`ds3d::datafilter`→`ds3d::datarender` 的載入機制與 [[DS710-SRC-30-LidarInferenceApp]] 完全一致（`NvDs3D_CreateDataLoaderSrc`/`NvDs3D_CreateDataRenderSink` API + `nvds3dfilter` 外掛），本篇僅說明本範例獨有的深度相機處理環節。

## 二、程式碼功能分類

### 1. `point2cloud_datafilter`——深度圖＋彩色圖對齊並反投影成 3D 點雲

README 說明該 filter 負責「把彩色影像與深度影像對齊（因為深度相機與彩色相機是兩個不同的實體感光元件，光軸與視角有偏移），並將深度＋彩色資料轉換成 3D 座標點（pointXYZ）與對應的彩色座標映射（pointCoordUV）」。所需的相機內參／外參（intrinsic/extrinsic）由 `realsense_dataloader` 讀取相機韌體內建校正資料後，放進 `ds3d/datamap` 一併傳遞下去，不需要使用者額外標定。

### 2. `GuardDataMap`——型別安全、RAII 風格的跨元件資料存取介面

```cpp
GuardDataMap dataMap;
Frame2DGuard depthFrame;
dataMap.getGuardData(kDepthFrame, depthFrame);        // 取得深度幀（RAII 包裝，自動管理生命週期）
DepthScale scale;
dataMap.getData(kDepthScaleUnit, scale);              // 取得深度值換算成實際距離的比例係數
FrameGuard pointFrame;
dataMap.getGuardData(kPointXYZ, pointFrame);           // 取得轉換後的 3D 點雲
IntrinsicsParam depthIntrinsics, colorIntrinsics;
ExtrinsicsParam d2cExtrinsics;
dataMap.getData(kDepthIntrinsics, depthIntrinsics);
dataMap.getData(kColorIntrinsics, colorIntrinsics);
dataMap.getData(kDepth2ColorExtrinsics, d2cExtrinsics);
```
`ds3d::datamap`（`ds3d/datamap`）是貫穿整條管線的通用資料容器，用具名鍵值（`kDepthFrame`/`kColorFrame`/`kPointXYZ`/`kPointCoordUV`/`kDepthIntrinsics` 等）存取異質資料（影像幀、點雲、相機參數），`GuardDataMap`／`Frame2DGuard`／`FrameGuard` 字尾的 `Guard` 命名慣例代表這些是 RAII 包裝類別，確保底層緩衝區（可能是 GPU 記憶體）在作用域結束時正確釋放，不需要使用者手動管理——這套 `datamap` 機制是 `ds3d` 系列範例（本篇、[[DS710-SRC-30-LidarInferenceApp]]、[[DS710-SRC-33-3dLidarSensorFusion]]）共用的核心抽象，讓不同感測器模態（光達點雲、深度相機、影像）都能透過同一套鍵值存取介面在 dataloader/datafilter/datarender 之間傳遞，不必為每種資料型態各自設計傳輸格式。

### 3. 深度視覺化的前景/背景裁切（`min_depth`/`max_depth`）與色彩映射

README 說明 2D 深度渲染可透過 `min_depth`/`max_depth` 設定過濾掉距離過近或過遠的雜訊（移除前景/背景干擾物），再用 `min_depth_color`/`max_depth_color`（`[R, G, B]` 三元組）定義深度值到顏色的漸層映射，讓深度資訊能以直觀的偽色（false color）影像呈現。

### 4. 3D 點雲渲染的 OpenGL 式視角參數

README 提及 `view_*` 系列欄位對應 OpenGL `gluLookAt()`（觀察點位置/視線方向）語意，`near`/`far`/`fov` 對應 `gluPerspective()`（近/遠裁切平面、視野角），顯示點雲渲染器底層直接沿用標準電腦圖學透視投影模型來設定虛擬攝影機視角，供使用者在設定檔中以熟悉的圖學術語調整 3D 點雲的觀察視角而不需要改程式碼。

## 三、與其他範例的關係

- `ds3d::dataloader`/`datafilter`/`datarender` 三段式載入機制與 `DsLidarInferAppContext` 風格的 pipeline 封裝同 [[DS710-SRC-30-LidarInferenceApp]]。
- `ds3d::datamap` 鍵值容器機制貫穿多感測器場景，對照 [[DS710-SRC-33-3dLidarSensorFusion]]（光達+視覺融合）。
- 相機內外參概念與 [[DS710-SRC-22-CanOrientationApp]] 的 Basler 相機 PFS 校正檔案屬性同為工業視覺常見的硬體校正資料。

## 相關筆記

- [[DS710-SRC-30-LidarInferenceApp]]
- [[DS710-SRC-33-3dLidarSensorFusion]]
- [[DS710-SRC-22-CanOrientationApp]]
