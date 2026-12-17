---
title: TensorRT 10.5.0 Quick Start Guide Ch01 - Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#introduction
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 1 章：TensorRT SDK 簡介與各章概要。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 1. Introduction

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#introduction>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

- TensorRT 是用於最佳化已訓練深度學習模型、以取得高效能推論的 SDK，包含推論最佳化器（optimizer）與執行用的 runtime；模型在任一框架訓練完成後，可藉 TensorRT 以更高吞吐量、更低延遲執行。
- 本指南涵蓋 TensorRT 的基本安裝、轉換與 runtime 選項，以及各自適用的情境。

### 各章概要

| 章 | 內容 |
|----|------|
| [[TRT1050-QS-Ch02-InstallingTensorRT]] | 多種簡單的安裝方式 |
| [[TRT1050-QS-Ch03-TheTensorRTEcosystem]] | 以流程圖說明轉換與部署流程的類型與優缺點 |
| [[TRT1050-QS-Ch04-ExampleDeploymentUsingONNX]] | 轉換與部署的基本步驟，介紹後續章節會用到的概念 |
| [[TRT1050-QS-Ch05-ONNXConversionAndDeployment]] | PyTorch 匯出 ONNX 的概觀與 Jupyter notebook 指引 |
| [[TRT1050-QS-Ch06-UsingTheTensorRTRuntimeAPI]] | 以 C++ 與 Python API 做影像語意分割的教學 |

若想要更高層、可快速部署模型的應用，請參考 NVIDIA Triton Inference Server Quick Start。

---
上一篇：[[TRT1050-QS-Intro]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch02-InstallingTensorRT]]
