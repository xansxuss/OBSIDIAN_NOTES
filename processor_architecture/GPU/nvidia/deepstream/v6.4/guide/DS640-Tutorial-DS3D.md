---
title: DeepStream 6.4 官方文件 - DeepStream 3D Custom Manual
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_3D_Custom_Manual.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: ds3d框架三大元件(dataloader/datafilter/datarender)自訂函式庫開發手冊，YAML設定、各元件掛載的Gst-plugin。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Tutorial
  - DS3D
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream 3D Custom Manual

## 概述

`ds3d` 是專為 **DeepStream 3D（感測器融合）處理**設計的框架，與 GStreamer/GLib 框架**無關**（agnostic），採用具備 ABI 相容層的現代 C++ 介面。框架可支援多種資料融合類型，開發者可為三大元件各自實作自訂函式庫：**dataloader（資料擷取）**、**datafilter（輸入輸出處理）**、**datarender（資料渲染）**。所有元件皆以 **YAML 格式**設定，並由對應的 Gst-plugin 載入。

## 三大元件與對應 Gst-plugin

### ds3d::dataloader — 資料擷取

負責擷取感測器原始資料（如 RGB-D 攝影機），由 **Gst-appsrc** 將資料帶入 DeepStream 管線。

```yaml
name: realsense_dataloader
type: ds3d::dataloader
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_dataloader_realsense.so
custom_create_function: createRealsenseDataloader
config_body:
  streams: [color, depth]
```

### ds3d::datafilter — 輸入輸出處理

由 [[DS640-PG-Gst-nvds3dfilter]] 插件載入，可用於 2D 深度資料處理、深度轉 3D 點雲擷取、光達推論等各類資料過濾/推論工作。

```yaml
name: point2cloud_datafilter
type: ds3d::datafilter
in_caps: ds3d/datamap
out_caps: ds3d/datamap
custom_lib_path: libnvds_3d_depth2point_datafilter.so
custom_create_function: createDepth2PointFilter
```

> 光達推論範例則改用 `libnvds_tritoninferfilter.so` + `createLidarInferenceFilter`，透過 Triton 做光達點雲推論。

### ds3d::datarender — 資料渲染

負責將處理後的 3D 資料渲染輸出（如 3D 點雲視覺化、寫入檔案）。

```yaml
name: point-render
type: ds3d::datarender
in_caps: ds3d/datamap
custom_lib_path: libnvds_3d_gl_datarender.so
custom_create_function: createPointCloudDataRender
config_body:
  title: ds3d-point-cloud-test
```

## 自訂元件實作介面

各元件皆提供對應的 C++ 基底類別可繼承實作，例如：

```cpp
#include <ds3d/common/impl/impl_datafilter.h>
class TestFakeDataFilter : public impl::BaseImplDataFilter {
public:
    TestFakeDataFilter() = default;
protected:
    ErrCode flushImpl(...) override { ... }
    // ...
};
```

標頭檔位於 SDK 的 `sources/libs/ds3d/gst/` 底下。

## 典型應用（三元件串接範例）

**深度攝影機轉點雲管線**：
`realsense_dataloader`（擷取color+depth）→ `point2cloud_datafilter`（深度轉3D點雲）→ `point-render`（3D點雲渲染）

## 相關筆記

- [[DS640-PG-Gst-nvds3dfilter]] — 承載 `ds3d::datafilter` 自訂函式庫的官方插件
