---
title: "DeepStream 8.0 — Getting Started Ch2：Migration Guide"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Migration_guide.html
author:
published:
created: 2026-11-20
description: 從 DeepStream 7.1 升級至 8.0 的重點變更、破壞性改動與應用程式遷移步驟
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - 遷移指南
  - Migration
  - GStreamer
---

## 升級前注意事項

> **重要**：務必先了解如何將 DeepStream 7.1 自訂模型遷移至 8.0 再開始開發。

DS 8.0 基於 **TensorRT 10.9**（x86）與 **CUDA 12.8**，與 7.1 的 TRT 10.3 / CUDA 12.6 不相容，原有 engine/plan 檔案需重新生成。

## 破壞性改動（Breaking Changes）

### 移除的模型
DS 8.0 移除部分內建模型，升級前需確認自用模型是否受影響，詳見官方 Release Notes。

### Gst-nveglglessink 棄用
- `Gst-nveglglessink` 插件已**棄用**
- Jetson 請改用 `Gst-nv3dsink`
- x86 仍可使用 `nveglglessink`，但建議評估替代方案

### Triton 版本更新
- x86：Triton 25.03（2.56.0）
- Jetson：Triton 25.08（2.60.0）
- 若自行遷移 Triton 版本，參考官方 Triton release notes

## 執行 7.1 編譯的應用程式於 8.0 環境

建立函式庫符號連結，讓舊版應用程式能找到相依函式庫：

```bash
mkdir /opt/nvidia/deepstream/deepstream-7.1
mkdir /opt/nvidia/deepstream/deepstream-7.1/lib
ln -s /opt/nvidia/deepstream/deepstream-8.0/lib/* \
      /opt/nvidia/deepstream/deepstream-7.1/lib/
```

## 重新編譯 7.1 應用程式於 8.0

### 前置步驟
修改 Makefile，將版本旗標改為 8.0：
```makefile
NVDS_VERSION = 8.0
```

### 選項一：整批替換
將 DeepStream 8.0 的 `sources/apps` 目錄整個替換為 7.1 的 `sources/apps`，再編譯。

### 選項二：個別應用程式
針對各應用程式單獨編譯，依賴 `apps-common` 目錄。  
若使用最新版 `apps-common`，可能需要調整部分函式呼叫（因函式定義有所更動）。

## OpenCV 支援（選用）

OpenCV 自 DS 6.1 起已棄用。若仍需在 `nvdsinfer` 或 `gst-dsexample` 中啟用：

```makefile
# 在對應元件的 Makefile 中加入
WITH_OPENCV=1
```

詳見各元件的 README 說明。

## TensorRT Engine 相容性

DS 7.1（TRT 10.3）產生的 engine 檔案**無法**在 DS 8.0（TRT 10.9）使用，需重新執行推論配置讓 DS 自動重建 engine。

## 相關筆記

- [[Ch1-Welcome]] — DS 8.0 架構概觀
- [[Ch3-Installation]] — 安裝步驟
