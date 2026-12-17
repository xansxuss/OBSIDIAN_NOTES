---
title: "DeepStream 8.0 Plugin Guide — Gst-nvtracker"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvtracker.html
author:
published:
created: 2026-11-20
description: Gst-nvtracker 物件追蹤插件的架構、內建追蹤器比較、Gst Properties 與設定檔說明
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvtracker
  - NvDCF
  - NvDeepSORT
  - 物件追蹤
---

## 功能概述

Gst-nvtracker 讓 DeepStream pipeline 使用低階追蹤函式庫，為偵測到的物件持續分配唯一追蹤 ID。

- 插件先查詢低階函式庫所需的輸入色彩格式與記憶體類型，再自動轉換影像緩衝區
- NvDCF、MaskTracker、NvDeepSORT 需要 NV12 或 RGBA；IOU 與 NvSORT 不需要影像資料
- 多路串流的影像與偵測結果打包成 frame batch，以單次 API 呼叫送入低階函式庫（利於 GPU 批次處理）
- 輸出直接寫回 `NvDsBatchMeta` 與 `NvDsObjectMeta`（追蹤框座標、追蹤信心度、物件 ID），不產生獨立輸出結構
- 支援動態增減串流、依 pipeline 事件重設追蹤 ID、輸出自訂雜項資料（如 Re-ID 特徵）

---

## 低階函式庫架構（NvDsTracker API）

低階追蹤函式庫需實作 `nvdstracker.h` 定義的 `NvMOT_*` 函式：

| 函式 | 用途 |
|------|------|
| `NvMOT_Query` | 初始化前查詢能力（色彩格式、記憶體類型、是否支援 batch 與過去幀資料） |
| `NvMOT_Init` | 建立 context，審核設定並預先配置資源 |
| `NvMOT_Process` | 送入 frame batch 與偵測框，輸出追蹤結果 |
| `NvMOT_RetrieveMiscData` | 取得雜項資料（如 Re-ID 特徵、影子追蹤物件），寫入 `batch_user_meta_list` |
| `NvMOT_RemoveStreams` | 選用：串流移除時釋放資源（僅 batch 模式有效） |
| `NvMOT_DeInit` | 清除 context 並釋放資源 |

> 低階函式庫必須支援 batch 處理才能使用 `NvMOT_Process`。

---

## 內建追蹤器比較（NvMultiObjectTracker）

內建參考函式庫採統一架構，透過設定檔啟用不同模組：

| 追蹤器 | 演算法 | 是否需影像 | 特點 |
|--------|--------|-----------|------|
| **IOU** | 相鄰兩幀偵測框 IOU 關聯 | 否 | 最輕量，適合基準測試 |
| **NvSORT** | SORT + 級聯資料關聯 + Kalman filter | 否 | 效率高，純框座標追蹤 |
| **NvDeepSORT** | Re-ID 神經網路（TRT 加速）+ 外觀相似度 + 框近似度 | 是（RGBA/NV12） | 重識別精度高，計算成本較高 |
| **NvDCF** | 判別式相關濾波器（DCF）+ 框近似度 | 是（RGBA/NV12） | 無偵測結果時仍可獨立追蹤 |
| **MaskTracker**（Developer Preview）| SAM2 分割追蹤 | 是 | 追蹤 + 分割，可從遮罩生成更精確的框 |

---

## 主要 Gst Properties

| 屬性 | 說明 |
|------|------|
| `tracker-width` / `tracker-height` | 追蹤解析度，影像先縮放至此尺寸 |
| `ll-lib-file` | 低階追蹤函式庫路徑（如 `libnvds_nvmultiobjecttracker.so`） |
| `ll-config-file` | 低階函式庫設定檔，分號分隔多個檔案（搭配 sub-batches） |
| `gpu-id` | 指定 GPU（僅 dGPU） |
| `compute-hw` | 縮放運算引擎：0 預設、1 GPU、2 VIC（僅 Jetson） |
| `display-tracking-id` | 是否在 OSD 顯示追蹤 ID |
| `tracking-id-reset-mode` | 依 stream reset 或 EOS 事件重設 ID（0–3） |
| `sub-batches` | 拆分 batch 為子批次，各由獨立執行緒處理，可使用不同設定檔 |
| `input-tensor-meta` / `tensor-meta-gie-id` | 是否使用 Gst-nvdspreprocess 的 tensor meta |
| `user-meta-pool-size` | 雜項資料緩衝池大小 |
| `tracking-surface-type` | 追蹤用的 surface 串流類型（預設 0） |

---

## 設定檔重點（YAML）

### BaseConfig
- `minDetectorConfidence`：低於此信心值的偵測結果會被過濾

### TargetManagement
- `probationAge`：新目標試用期（Late Activation），通過才正式輸出 ID
- `maxShadowTrackingAge`：無偵測結果時的影子追蹤最大幀數
- `useUniqueID`：是否使用每串流隨機高 32 位元 ID
- `preserveStreamUpdateOrder`：保證 ID 順序一致（開啟後效能較低）
- `maxTargetsPerStream`：每串流記憶體預配置上限

### Data Association
- `associationMatcherType`：0 貪婪匹配 / 1 級聯資料關聯
- `checkClassMatch`：是否同類別才能關聯
- 各項相似度權重與門檻

### StateEstimator
- 類型：Simple-bbox / Regular-bbox / Simple-location Kalman filter
- 可設定雜訊參數（過程雜訊、觀測雜訊）

### ObjectModelProjection（SV3DT）
- 啟用單視角 3D 追蹤
- 需提供各串流的相機投影矩陣與人體模型資訊

### Re-ID
- `reidType`：啟用 Re-ID 特徵提取（計算成本高）
- `reidExtractionInterval`：Re-ID 計算間隔，可調整平衡精度與效能

---

## Sub-batching（子批次）

將多路串流的 batch 拆分為多個子批次，每個子批次由獨立執行緒處理：
- 可各自使用不同低階函式庫設定檔
- 使用 VPI 後端時，每個實例最多支援 128 路串流，超過需以 sub-batches 拆分
- `sub-batch-err-recovery-trial-cnt`：子批次發生致命錯誤時的重新初始化次數（Alpha 功能）

---

## 注意事項

- IOU、NvSORT、NvDeepSORT 不產生信心值，`tracker_confidence` 預設為 `1.0`
- 需保持 ID 一致性時，同時設定 `preserveStreamUpdateOrder: 1` 與 deepstream-app 的 `batched-push-timeout=-1`
- 追蹤器原始碼位於 `sources/gst-plugins/gst-nvtracker/`，可依需求修改

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — TensorRT 推論插件
- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件
