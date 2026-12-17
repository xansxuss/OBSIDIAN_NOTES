---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdsxfer"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsxfer.html
author:
published:
created: 2026-11-20
description: Gst-nvdsxfer 透過 NVLink 在多張 dGPU 之間傳輸影像緩衝區，實現跨 GPU 管線設計
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdsxfer
  - NVLink
  - 多GPU
  - dGPU
---

## 功能概述

Gst-nvdsxfer 使用 CUDA API 與 NVLINK 技術，在多張離散 GPU（dGPU）之間傳輸 `NvBufSurface` 影像緩衝區，讓 DeepStream 管線可以跨 GPU 分配推論工作負載。

> **限制：僅支援 x86 平台，不支援 Jetson**

---

## 輸入與輸出

| 方向 | 資料 |
|------|------|
| 輸入 | 批次 GstBuffer + NvDsBatchMeta，NV12 / I420 / RGBA（NVMM） |
| 輸出 | 批次 GstBuffer + NvDsBatchMeta，NV12 / I420 / RGBA（NVMM） |

> **注意**：不支援跨 GPU 傳輸時進行格式轉換或縮放

---

## 主要 Gst Properties

| 屬性 | 型別與範圍 | 預設值 | 說明 |
|------|-----------|--------|------|
| `gpu-id` | Unsigned int, 0–4294967295 | 0 | 本端 GPU 裝置 ID |
| `p2p-gpu-id` | Int, -1–1024 | -1 | 目標 GPU 的 P2P ID；-1 代表停用 P2P |
| `batch-size` | Unsigned int, 0–4294967295 | 1 | 最大批次緩衝區數量 |
| `buffer-pool-size` | Unsigned int, 2–16 | 4 | 插件內部緩衝池大小 |
| `nvbuf-memory-type` | Enum | 0 | 輸出緩衝記憶體類型（0=平台預設、1=Pinned、2=Device、3=Unified） |

---

## NVLink 設定要求

1. 兩張 dGPU 必須透過 **NVLink Bridge Connector** 實體連接
2. 啟用管線前先確認 NVLink 狀態：
   ```bash
   nvidia-smi nvlink -s
   ```
3. 若兩 GPU 間不支援 P2P，**不要**設定 `p2p-gpu-id`，否則管線會失敗

---

## 典型使用場景

### 場景一：PGIE 與 SGIE 分散在不同 GPU

```bash
gst-launch-1.0 multifilesrc location=sample_1080p.h265 loop=true ! h265parse ! queue ! \
  nvstreammux batch-size=1 ! nvinfer config-file-path=config_infer_primary.txt ! queue ! \
  nvdsxfer gpu-id=1 p2p_gpu_id=0 ! queue ! \
  nvtracker gpu-id=1 ! nvinfer config-file-path=config_infer_secondary.txt ! ...
```

### 場景二：Decode+Mux 與推論分散在不同 GPU

```bash
# GPU 0：Decode + StreamMux
# GPU 1：PGIE + Tracker + SGIE
nvdsxfer gpu-id=1 p2p_gpu_id=0
```

---

## 適用場景整理

| 配置 | GPU 0 | GPU 1 |
|------|-------|-------|
| 1 | Decode + Mux + PGIE | Tracker + SGIE |
| 2 | Decode + Mux | PGIE + Tracker + SGIE |
| 3 | 4路 Decode + Mux + PGIE | Tracker + SGIE |
| 4 | 4路 Decode + Mux | PGIE + Tracker + SGIE |
| 5 | Mux + PGIE + Tracker + SGIE | 4路 Decode（傳回 GPU 0） |

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — 推論插件（PGIE/SGIE）
- [[DS800-PG-Gst-nvtracker]] — 追蹤插件
- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件
