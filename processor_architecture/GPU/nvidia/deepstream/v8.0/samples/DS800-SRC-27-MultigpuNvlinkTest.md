---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-multigpu-nvlink-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-multigpu-nvlink-test/deepstream_multigpu_nvlink_test_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-multigpu-nvlink-test-app 原始碼解析：gst-nvdsxfer外掛模擬雙dGPU+NVLINK的跨GPU資料搬移，position參數決定nvxfer插入管線位置，p2p-gpu-id切換NVLINK/PCIe路徑
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NVLINK
  - MultiGPU
  - nvdsxfer
---

# deepstream-multigpu-nvlink-test-app 原始碼解析

> 檔案：`deepstream_multigpu_nvlink_test_app.c` ＋ YAML 設定檔 `dsmultigpu_config.yml`。僅支援 x86（dGPU，不支援 Jetson），示範 **`gst-nvdsxfer`** 外掛如何在雙 dGPU 系統中，透過 **NVLINK**（或退而求其次走 PCIe）把推論中介資料從一張 GPU 搬到另一張 GPU，模擬真實的多 GPU 協同推論場景。管線拓樸與 [[DS800-SRC-24-DeepstreamApp]] 的核心鏈（decode→streammux→pgie→tracker→sgie→tiler→osd）相同，差異只在**於鏈路中插入一個 `nvxfer` 跨 GPU 搬移節點**。

## 一、`nvxfer` 的三種插入位置（`position` 參數）

```yaml
nvxfer:
  gpu-id: 1        # nvxfer 處理後，下游元件執行所在的 GPU
  p2p-gpu-id: 0     # 資料來源（上游元件）所在的 GPU
  position: 0       # 0 | 1 | 2
```
```
position 0: Decoder(s) → Streammux → PGIE          → nvxfer → Tracker → SGIE(s)
position 1: Decoder(s) → Streammux          → nvxfer → PGIE → Tracker → SGIE(s)
position 2: Decoder(s) → Streammux → PGIE → Tracker        → nvxfer → SGIE(s)
```
三種 `position` 對應三種「在管線的哪個階段把資料從 GPU A 搬到 GPU B」的模擬情境：PGIE 前搬移（解碼在一張卡、推論在另一張卡）、PGIE 後搬移（主推論在一張卡、追蹤+次推論在另一張卡）、Tracker 後搬移（偵測追蹤在一張卡、二次分類在另一張卡）。README 特別提醒：**選用哪個 `position`，PGIE 與 Tracker 元件各自的 `gpu-id` 屬性也要跟著對應調整**，確保元件實際執行的 GPU 與 `nvxfer` 搬移後的資料所在 GPU 一致，否則會出現跨 GPU 存取錯誤。

## 二、程式碼功能分類（依 README 架構推導，原始碼本身只是依此組裝管線）

### 1. NVLINK vs PCIe 路徑切換（`p2p-gpu-id`）

```yaml
p2p-gpu-id: 0     # 設為實際 GPU id → 啟用 NVLINK P2P 直連傳輸
p2p-gpu-id: -1    # 設為 -1 → 停用 NVLINK，改走系統 PCIe 匯流排（效能較低）
```
`nvxfer` 內部依 `p2p-gpu-id` 是否為合法 GPU id 決定走哪條硬體資料路徑：NVLINK 是 NVIDIA 專屬的高頻寬 GPU 間直連互連技術（遠高於傳統 PCIe 頻寬），讓兩張有實體 NVLINK 橋接的 dGPU 之間可以直接搬移記憶體內容而不必繞經系統記憶體或 CPU；README 明確指出**目前應用程式僅支援兩張 dGPU 間的資料搬移**，三張以上的多 GPU 拓樸不在此範例支援範圍。

### 2. 批次化與 streammux 逾時機制（與標準範例相同）

README 重申標準 `nvstreammux` 行為：`width`/`height` 決定批次輸出解析度（輸入解析度不同會被縮放對齊）；`batched-push-timeout` 決定等待湊滿一批的最長時間，逾時則用當下已到達的 buffer 先行推送（RTSP 來源常見情境），設為 `-1` 則無限期等待湊滿整批——這部分與其他使用 `nvstreammux` 的範例（如 [[DS800-SRC-24-DeepstreamApp]]）行為一致，本範例沒有特別改動。

### 3. `nvmultistreamtiler` 的 row-major 排列規則

README 指出 tiler 依照 `stream-id` 以 row-major 順序排列畫面（從 stream 0 開始，由左至右排滿第一列，再換下一列）——這是 tiler 元件的固定排列慣例，與 [[DS800-EXT-39-NvDsVisualization]] 的 `NvDsTiler` 規格一致，本範例僅驗證其在跨 GPU 搬移資料後仍能正確拼接顯示。

### 4. H.265 輸入限定

README 明確說明本範例「接受一或多路 H.265 視訊串流作為輸入」，與其他範例多半泛用 H.264/H.265 不同，這是此範例針對特定測試情境（配合 NVLINK 效能驗證用的標準測試素材）做的簡化限制，非 `nvxfer` 本身的技術限制。

## 三、與其他範例的關係

- 標準 `nvstreammux`／`nvmultistreamtiler` 行為對照 [[DS800-SRC-24-DeepstreamApp]]。
- 跨裝置／跨節點高速資料搬移的設計精神（繞過較慢路徑直連目的端）與 [[DS800-SRC-23-UcxTest]]（RDMA 跨主機）、[[cufile-gds]]（GPUDirect Storage）同屬一脈：本範例是「同主機內跨 GPU」，UCX 範例是「跨主機」，GDS 筆記是「GPU↔儲存裝置」，三者分別對應不同的 GPUDirect／P2P 直連資料路徑應用場景。

## 相關筆記

- [[DS800-SRC-24-DeepstreamApp]]
- [[DS800-SRC-23-UcxTest]]
- [[cufile-gds]]
