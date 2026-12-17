---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-3d-depth-camera
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-3d-depth-camera/deepstream_3d_depth_camera_main.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-3d-depth-camera 原始碼解析：Intel RealSense D435深度相機ds3d dataloader/datafilter/datarender管線，深度轉3D點雲(depth2point)與GLES點雲渲染，GuardDataMap型別安全資料存取。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - ds3d
  - RealSense
  - DepthCamera
  - PointCloud
---

# deepstream-3d-depth-camera 原始碼解析

> 設定檔驅動的 `ds3d` 系列範例（架構同 [[DS640-SRC-30-LidarInferenceApp]]），使用 **Intel RealSense D435** 深度相機，示範深度（depth）＋彩色（color）畫面擷取、對齊、轉換成 3D 點雲，並以 GLES 即時渲染。提供兩條管線：(a) 2D 深度/彩色疊圖渲染，(b) 深度轉 3D 點雲再渲染。

相關筆記：[[DS640-SRC-30-LidarInferenceApp]]、[[DS640-SRC-22-CanOrientationApp]]

## 一、兩條管線拓樸

```
(a) 2D 深度渲染：
    realsense_dataloader(擷取深度+彩色) → depth-render(GLES 同視窗顯示深度+彩色)

(b) 3D 點雲渲染：
    realsense_dataloader(擷取深度+彩色) → point2cloud_datafilter(深度+彩色對齊，轉 XYZ 點雲) → point-render(GLES 點雲渲染)
```
兩條管線共用同一個 `realsense_dataloader`（`custom_lib_path: libnvds_3d_dataloader_realsense.so`），差異只在下游：(a) 直接把深度/彩色畫面送進 2D 疊圖渲染器；(b) 多插入一段 `datafilter`（`libnvds_3d_depth2point_datafilter.so`）把深度圖轉換成真正的 3D 座標點雲。三段式 `ds3d::dataloader`→`ds3d::datafilter`→`ds3d::datarender` 的載入機制與 [[DS640-SRC-30-LidarInferenceApp]] 完全一致。

## 二、程式碼功能分類

### 1. `point2cloud_datafilter`——深度圖＋彩色圖對齊並反投影成 3D 點雲

該 filter 負責「把彩色影像與深度影像對齊（因為深度相機與彩色相機是兩個不同的實體感光元件，光軸與視角有偏移），並將深度＋彩色資料轉換成 3D 座標點（pointXYZ）與對應的彩色座標映射（pointCoordUV）」。所需的相機內參／外參由 `realsense_dataloader` 讀取相機韌體內建校正資料後一併傳遞下去，不需要使用者額外標定。

### 2. `GuardDataMap`——型別安全、RAII 風格的跨元件資料存取介面

```cpp
GuardDataMap dataMap;
Frame2DGuard depthFrame;
dataMap.getGuardData(kDepthFrame, depthFrame);
FrameGuard pointFrame;
dataMap.getGuardData(kPointXYZ, pointFrame);
IntrinsicsParam depthIntrinsics, colorIntrinsics;
dataMap.getData(kDepthIntrinsics, depthIntrinsics);
```
`ds3d::datamap` 是貫穿整條管線的通用資料容器，用具名鍵值存取異質資料（影像幀、點雲、相機參數），`Guard` 字尾代表這些是 RAII 包裝類別，確保底層緩衝區在作用域結束時正確釋放。這套機制是 `ds3d` 系列範例（本篇、[[DS640-SRC-30-LidarInferenceApp]]）共用的核心抽象。

### 3. 深度視覺化的前景/背景裁切（`min_depth`/`max_depth`）與色彩映射

2D 深度渲染可透過 `min_depth`/`max_depth` 設定過濾掉距離過近或過遠的雜訊，再用 `min_depth_color`/`max_depth_color` 定義深度值到顏色的漸層映射，呈現偽色影像。

### 4. 3D 點雲渲染的 OpenGL 式視角參數

`view_*` 系列欄位對應 OpenGL `gluLookAt()` 語意，`near`/`far`/`fov` 對應 `gluPerspective()`，顯示點雲渲染器底層沿用標準電腦圖學透視投影模型來設定虛擬攝影機視角。

## 三、與其他範例的關係

- `ds3d::dataloader`/`datafilter`/`datarender` 三段式載入機制同 [[DS640-SRC-30-LidarInferenceApp]]。
- 相機內外參概念與 [[DS640-SRC-22-CanOrientationApp]] 的 Basler 相機 PFS 校正檔案屬性同為工業視覺常見的硬體校正資料。

## 相關筆記

- [[DS640-SRC-30-LidarInferenceApp]]
- [[DS640-SRC-22-CanOrientationApp]]
