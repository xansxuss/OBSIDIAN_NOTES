---
title: DeepStream 7.1 Gst-nvdsxfer 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsxfer.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsxfer 單機多 dGPU 間透過 NVLink P2P 複製影像資料，屬性、管線切分範例與限制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsxfer
  - MultiGPU
  - NVLink
---

# DeepStream 7.1 Gst-nvdsxfer 插件

## 一、功能概述

- 在**單機、單一應用程式**內的多張 dGPU 之間複製影像資料
- 使用 CUDA API + **NVLink** 直接 GPU-to-GPU 傳輸
- 僅 **x86**；Jetson + dGPU 尚未支援

| 方向 | 內容 |
|------|------|
| 輸入 | CUDA 記憶體（NvBufSurface）批次 buffer + NvDsBatchMeta；NV12 / I420 / RGBA（NVMM） |
| 輸出 | 相同格式批次 buffer + NvDsBatchMeta |

## 二、GObject 屬性

| 屬性 | 說明 | 範圍 / 預設 |
|------|------|-------------|
| `batch-size` | 每批最大 buffer 數 | 預設 1 |
| `buffer-pool-size` | 內部 pool buffer 數 | 2~16，預設 4 |
| `gpu-id` | 目標 GPU | 預設 0 |
| `p2p-gpu-id` | P2P 對端 GPU（範例寫 `p2p_gpu_id`） | -1~1024，預設 -1（停用 P2P） |
| `nvbuf-memory-type` | 輸出記憶體：0 預設、1 pinned、2 device、3 unified | 預設 0 |

## 三、傳輸路徑

- 透過 **NVLink bridge** 連接 dGPU；以 `nvidia-smi nvlink -s` 檢查連線狀態
- 若 P2P 不可用，管線會**失敗**；需移除 `p2p_gpu_id` 才能以非 P2P 執行

## 四、範例管線切分

範例皆使用 1080p H.265 基本串流：

| 情境 | GPU 0 | GPU 1 |
|------|-------|-------|
| 單路 | 解碼 + mux | PGIE + tracker + SGIE（另一變體移動不同階段） |
| 4 路 | 4 路解碼 + mux | 推論 + 追蹤 |
| 8 路 | 4 路解碼 + mux（另 4 路從 GPU1 經 nvdsxfer 傳入） | 4 路解碼；推論 / 追蹤可放 GPU0 或 GPU1 |

```bash
# 示意：GPU0 解碼批次化，GPU1 推論
gst-launch-1.0 filesrc location=sample_1080p_h265.h265 ! h265parse ! nvv4l2decoder gpu-id=0 \
  ! m.sink_0 nvstreammux name=m gpu-id=0 batch-size=1 width=1920 height=1080 \
  ! nvdsxfer gpu-id=1 p2p-gpu-id=0 \
  ! nvinfer gpu-id=1 config-file-path=config_infer_primary.txt \
  ! nvtracker gpu-id=1 ... ! fakesink
```

> 官方範例僅為示範，未最佳化；完整實作見 `deepstream-multigpu-nvlink-test`。

## 五、限制

- 僅 x86；不支援 Jetson + dGPU
- 單機單應用程式多 dGPU；**只驗證過 2 張 dGPU**
- GPU 間複製**不做**格式轉換或縮放
- 需要有作用中的 NVLink bridge；P2P 失敗即管線失敗
- 範例預設使用舊版 streammux，新版需 `USE_NEW_NVSTREAMMUX=yes`

## 相關筆記

- [[DS710-PG-Gst-nvdsucx]] — 跨主機 RDMA 傳輸
- [[DS800-PG-Gst-nvdsxfer]] — DS 8.0 版本（可對照）
