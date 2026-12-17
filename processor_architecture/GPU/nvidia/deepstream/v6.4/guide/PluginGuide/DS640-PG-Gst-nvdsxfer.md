---
title: DeepStream 6.4 插件指南 - Gst-nvdsxfer
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsxfer.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsxfer透過NVLINK在多張dGPU間做資料傳輸，僅支援x86單節點單應用多dGPU場景，不含格式轉換。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsxfer
  - nvidia
  - multi-GPU
---

# DeepStream 6.4 插件指南 - Gst-nvdsxfer

## 功能概述

`Gst-nvdsxfer` 插件負責在**多張獨立 dGPU 之間做資料傳輸**，**僅支援 x86 平台**。資料透過 **NVLINK Bridge Connector** 連接的 dGPU 之間傳輸。

> 使用限制：
> - 目前僅支援**單一節點、單一應用程式（Single Node, Single Application）**的多 dGPU 場景
> - 做資料複製時**不支援影像格式轉換或縮放**（輸入輸出格式須一致）
> - 使用前務必先確認兩張 dGPU 之間的 NVLINK 狀態為 active（可用指令 `nvidia-smi nvlink -s` 檢查）

## 輸入與輸出

- **輸入**：
  - 批次化（batched）Gst Buffer
  - `NvDsBatchMeta`
  - 原始視訊格式：NV12、I420、RGBA（NVMM）
- **輸出**：透過 NVLINK 複製到目標 GPU 上的同格式資料

## 典型用途

當一條管線中**前段在 GPU 0 上解碼/預處理**，**後段推論需要在 GPU 1 上**執行（例如負載平衡或特定模型只部署在某張卡上）時，用 `Gst-nvdsxfer` 把資料從 GPU 0 透過 NVLINK 複製到 GPU 1，避免走較慢的 PCIe/系統記憶體路徑。

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — 批次化輸入通常來自streammux
- [[DS640-PG-Gst-nvinfer]] — 推論插件常是nvdsxfer輸出後的下一節點
