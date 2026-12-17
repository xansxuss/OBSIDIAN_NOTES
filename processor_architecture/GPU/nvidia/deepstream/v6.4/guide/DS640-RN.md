---
title: DeepStream 6.4 版本發行說明（新功能）
source: https://docs.nvidia.com/metropolis/deepstream/DeepStream_6.4_Release_Notes.pdf
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 Release Notes 新功能整理：TAO整合、Tracker ReID精度提升、新版nvstreammux、Graph Composer 3.1.0、JetPack 6.0 DP。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - ReleaseNotes
  - nvidia
---

# DeepStream 6.4 版本發行說明（新功能）

> 文件編號：RN-09353-003，2023年12月14日發布（Advance Information，內容可能變動）。適用平台：Tesla、Ampere、Hopper、Ada Lovelace、Jetson AGX Orin、Orin NX、Orin Nano。

## 新功能一覽

### 模型與整合
- 整合 **NVIDIA TAO toolkit**（前身為 Transfer Learning Toolkit）模型，來源為 `deepstream_tao_apps` repository，分支 `release/tao5.1_ds6.4ga`
- Tracker 新增支援 **NVIDIA TAO 與 ONNX 模型**

### 追蹤（nvtracker）
- **提升 ReID（Re-Identification）精度**

### 串流批次化（nvstreammux）
- **新版 Gst-nvstreammux 插件強化**，可透過環境變數 `USE_NEW_NVSTREAMMUX=yes` 啟用，支援視訊會議等新使用情境（取代舊版nvstreammux的批次化邏輯）

### 平台與相依套件
- Jetson 套件基於 **JetPack 6.0 DP（對應 L4T r36.2 release）**
- x86/dGPU 與 Jetson 單一套件釋出

### Graph Composer
- **Graph Composer 3.1.0** 一併隨此版本釋出

## 支援平台

| 分類 | 支援清單 |
|------|----------|
| GPU | NVIDIA Tesla、Ampere、Hopper、Ada Lovelace |
| Jetson | AGX Orin、Orin NX、Orin Nano |
| 作業系統 | Ubuntu 22.04（x86），JetPack 6.0 DP（Jetson） |

## 對照：前一版（6.3）重點回顧

官方 Release Notes 慣例會一併列出前一版新功能供對照（6.4 文件本身提及 6.3 的重點包含 Triton 22.03/23.01 支援、Rivermax v1.20、JetPack 5.1.2 GA 等），閱讀時可對照理解版本間的演進脈絡，但這些屬於 6.3 版本的既有功能，6.4 僅是沿用。

## 相關筆記

- [[DS640-Overview]] — DS 6.4 文件總覽與架構介紹
- [[DS710-RN]] — DS 7.1 Release Notes（可對照後續版本的功能演進：7.0 在 6.4 基礎上新增了 pipeline latency 量測、整合/獨立GPU偵測等）
