---
title: DeepStream 7.1 Ch2 遷移指南（7.0 → 7.1）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Migration_guide.html
author: NVIDIA
published: 2024-10-22
created: 2026-11-23
description: 從 DeepStream 7.0 遷移至 7.1 的 TensorRT 版本相容性與自訂模型重新匯出注意事項。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-7.1
  - Migration
  - TensorRT
  - nvidia
---

# DeepStream 7.1 Ch2 遷移指南（7.0 → 7.1）

## TensorRT 版本變更

DeepStream 7.1 在 x86 與 Jetson 平台皆升級至 **TensorRT 10.3.0.26**。此版本**不與 TensorRT 8.x 系列保持相容**，是本次遷移最主要的斷點（breaking change）。

> 官方原文僅聚焦於 TensorRT 與模型遷移層面，**未提及任何 API 層級的變更**。

## 斷點影響

使用舊版 TensorRT（8.x）建置的模型，其 calibration cache 檔案需要**重新產生**，無法直接沿用。

## 遷移步驟

| 情境 | 建議作法 |
|------|----------|
| 新使用者，或不需要沿用舊模型 | 直接從 NGC 下載最新模型即可，無需額外遷移 |
| 需沿用舊版 DeepStream / TensorRT 模型 | 重新產生 calibration cache 檔案；建議使用 TAO Toolkit 原生工具（參見 TAO Toolkit 文件「Exporting a Model」章節範例） |

## 小結

此次遷移的核心工作集中在**推論精度校正檔重建**，而非程式碼或 API 層級的調整。若專案使用 INT8 量化推論，務必在升級前確認 calibration cache 是否需要重新產生，否則可能導致推論精度異常或載入失敗。

## 相關筆記

- [[DS710-GS-Ch1-Welcome]] — DS 7.1 文件總覽
- [[DS710-GS-Ch3-Installation]] — 安裝指南（含 TensorRT 10.3.0.26 安裝步驟）
- [[DS800-APIGuide]] — DS 8.0 SDK API（可對照版本差異）
