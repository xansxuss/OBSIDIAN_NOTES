---
title: DeepStream 7.1 版本發行說明（新功能）
source: https://docs.nvidia.com/metropolis/deepstream/DeepStream_7.1_Release_Notes.pdf
author: NVIDIA
published: 2024-10-17
created: 2026-11-23
description: DeepStream 7.1 Release Notes 新功能整理：Triton 24.08、Service Maker Python、Tracker 強化、原始碼釋出與 Python binding 更新。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - ReleaseNotes
  - nvidia
---

# DeepStream 7.1 版本發行說明（新功能）

> 文件編號：RN-09353-003。適用平台：Tesla、Ampere、Hopper、Ada Lovelace、Jetson AGX Orin、Orin NX、Orin Nano。

## 新功能一覽

### 平台與相依套件
- 支援 **Triton 24.08**
- 支援 **Rivermax v1.40 / v1.50**
- Jetson 套件基於 **JetPack 6.1（r36.4 BSP）**

### Service Maker（Alpha）
- 新增 **Python 應用層**，開發者無需直接操作 GStreamer 程式模型即可建構管線
- Service Maker C++ API 可存取 tensor metadata

### 影像格式支援（x86/dGPU）
- nvvideoconvert 新增 **Gray 16 LE** 格式支援
- nvvideoconvert 新增 **UYVY（8-bit YCbCr 4:2:2）** 轉換

### Metadata
- 後處理插件（nvdspostprocess）可接收自訂前處理產生的輸出 tensor metadata

### 追蹤（nvtracker）
- 強化**單視角 3D 追蹤**
- 提升 **ReID 精度**

### 模型
- 整合 NVIDIA TAO 模型（來源：`deepstream_tao_apps` repository，分支 `release/tao_ds7.1ga`）

### 原始碼釋出
- `nvurisrcbin`
- 訊息代理 protocol adapter 與 nvmsgbroker API 原始碼（AMQP、Azure、Kafka、MQTT、Redis）

### Python Binding 與範例
- 新的 **PyPA 建置系統**，支援 pip 24.2
- **Pybind11 更新至 v2.13.0**
- 新增 binding：
  - `NvDsObjEncOutParams`、`NvDsObjEncUsrArgs`
  - 物件編碼器（object encoder）相關函式
  - `NvDsAnalyticsObjInfo.objStatus`
  - `NvDsObjReid`

### 穩定性
- 整體穩定性改善

## 相關筆記

- [[DS710-GS-Ch1-Welcome]] — DS 7.1 文件總覽
- [[DS710-GS-Ch2-Migration-Guide]] — 7.0 → 7.1 遷移指南
- [[DS800-ServiceMaker-Intro]] — DS 8.0 ServiceMaker（7.1 為 Alpha 版）
