---
title: DeepStream 7.1 Gst-nvtracker 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvtracker.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvtracker 多目標追蹤插件：GObject 屬性、NvMOT 低階 API、IOU/NvSORT/NvDeepSORT/NvDCF 比較、YAML 設定與單視角 3D 追蹤。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvtracker
  - MOT
  - ReID
  - NvDCF
---

# DeepStream 7.1 Gst-nvtracker 插件

## 一、功能概述

- 對偵測到的物件做**跨幀追蹤**並指派持續的 ID
- 可接任何實作 `NvDsTracker`（NvMOT）API 的低階函式庫；官方參考實作為 **NvMultiObjectTracker**

| 方向 | 內容 |
|------|------|
| 輸入 | 批次幀 Gst Buffer（NV12 / RGBA）+ 含 PGIE 偵測結果的 `NvDsBatchMeta` |
| 輸出 | Buffer 不變；更新 `NvDsObjectMeta` 的座標、追蹤信心、物件 ID |

## 二、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `tracker-width` / `tracker-height` | 追蹤器運算解析度（部分模式需 32 的倍數） | Int |
| `ll-lib-file` | 低階追蹤函式庫路徑 | String |
| `ll-config-file` | 低階設定檔（搭配 sub-batches 可用分號分隔多個） | Path / 清單 |
| `gpu-id` | GPU 編號（僅 dGPU） | Int |
| `tracking-surface-type` | 追蹤用 surface 類型 | Int ≥ 0（預設 0） |
| `display-tracking-id` | OSD 顯示追蹤 ID | Bool |
| `compute-hw` | 縮放引擎：0 預設、1 GPU、2 VIC（Jetson） | 0~2 |
| `tracking-id-reset-mode` | ID 重置：0 不重置、1 stream reset 時重置、2 EOS 後從 0 開始、3 兩者 | 0~3 |
| `input-tensor-meta` | 使用 nvdspreprocess 的 tensor meta | Bool |
| `tensor-meta-gie-id` | 對應的 tensor meta GIE ID | UInt |
| `sub-batches`（Alpha） | 將批次拆成子批次，各自獨立追蹤器實例 | 分號清單（來源 ID 對應）或冒號清單（子批次大小） |
| `sub-batch-err-recovery-trial-cnt`（Alpha） | 子批次嚴重錯誤後重新初始化次數（-1 = 無限） | Int ≥ -1 |
| `user-meta-pool-size` | 雜項資料 buffer pool 大小 | UInt > 0（例 32） |

## 三、低階追蹤函式庫 API（`nvdstracker.h`）

| 函式 | 呼叫時機 | 作用 |
|------|----------|------|
| `NvMOT_Query` | 初始化時一次 | 回報需要的色彩格式、記憶體類型、是否支援批次與 past-frame |
| `NvMOT_Init` | 收到幀之前 | 建立 context；可接受或拒絕設定；批次模式下所有串流共用一個 context |
| `NvMOT_Process` | 每批次 | 輸入一批幀（每串流最多一幀），填寫追蹤結果 |
| `NvMOT_RetrieveMiscData` | 每批次後 | 回傳使用者自訂雜項資料，存入 `batch_user_meta_list` |
| `NvMOT_RemoveStreams` | 移除來源時（選用，僅批次模式） | 釋放該串流資源 |
| `NvMOT_DeInit` | 結束時 | 清除 context、釋放資源 |

```
NvMOT_Query → NvMOT_Init → [NvMOT_Process → NvMOT_RetrieveMiscData]* → NvMOT_DeInit
```

## 四、追蹤器類型比較（NvMultiObjectTracker）

| 類型 | 原理 | 需要像素資料 | 特點 |
|------|------|:---:|------|
| **IOU** | 前後幀 BBox IOU 配對 | ❌ | 最基本基準線，可處理部分誤偵 / 漏偵 |
| **NvSORT** | BBox 距離串聯配對 + Kalman filter | ❌ | 運算量低 |
| **NvDeepSORT** | TensorRT 執行 Re-ID 網路 + 串聯配對 | ✅ | 支援任何 TensorRT 相容 Re-ID 模型 |
| **NvDCF** | 判別式相關濾波器（DCF）視覺追蹤 + BBox 距離 | ✅ | 偵測缺失時仍可追蹤；可選 Re-ID 重新關聯；可用 VPI crop-scaler / DCF（Alpha）、Jetson PVA backend（Alpha） |

## 五、YAML 設定重點

### BaseConfig
- `minDetectorConfidence`（預設 0.0）：過濾低信心偵測

### TargetManagement

| 參數 | 預設 | 說明 |
|------|------|------|
| `probationAge` | 5 | 試用期幀數，期滿才啟用（Late Activation） |
| `maxShadowTrackingAge` | 38 | 遺失目標在背景持續追蹤的幀數（Shadow Tracking） |
| `maxTargetsPerStream` | 30 | 每串流最大目標數 |
| `minIouDiff4NewTarget` | 0.5 | 新目標與既有目標的最小 IOU 差 |
| `enableBboxUnClipping` | 0 | BBox 反裁切 |
| `preserveStreamUpdateOrder` | 0 | 多次執行間保持 ID 順序一致 |
| `useUniqueID` | — | 目標 ID 高 32 位元使用每串流隨機值 |

### TrajectoryManagement
`enableReAssoc`、`minTrackletMatchingScore`、`trajectoryProjectionLength`、`maxTrackletMatchingTimeSearchRange` 等 tracklet 配對參數，用於**目標重新關聯**。

### StateEstimator
`stateEstimatorType`：0 dummy、1 simple-bbox KF、2 regular-bbox KF、3 simple-location KF；另有 process / measurement noise 變異數。

### ReID
| 參數 | 說明 |
|------|------|
| `reidType` | 0 dummy、1 NvDeepSORT、2 重新關聯、3 兩者 |
| `reidHistorySize` | 特徵歷史長度 |
| `keepAspc` | 保持長寬比 |
| `reidExtractionInterval` | 特徵擷取間隔 |

### ObjectModelProjection（3D）
每串流 `cameraModelFilepath`，以及 `outputVisibility`、`outputFootLocation`、`outputConvexHull` 輸出旗標。

> DataAssociator、VisualTracker 區段官方頁面內容較長，未完整節錄。

## 六、輸出 Metadata

| 類型 | 說明 |
|------|------|
| Past-frame 資料 | 試用期間的追蹤結果，在目標啟用後補報（需啟用 past-frame） |
| Shadow tracking | 未配對到偵測的目標於背景保留，標記為 inactive |
| Re-ID tensor | 物件 embedding 可輸出至 metadata（L2 正規化） |
| 雜項資料 | 已終止軌跡、3D 資料（可見度、腳點位置、凸包）以 user meta 輸出 |

## 七、單視角 3D 追蹤（Alpha，DS 6.4 起）

- 每串流提供 **3×4 投影矩陣** + 圓柱人體模型（身高、半徑）→ 在世界座標中追蹤
- 輸入 BBox 會還原成全身框，改善部分遮擋
- 矩陣選項：`projectionMatrix_3x4`（含主點偏移）、`projectionMatrix_3x4_w2p`（直接像素映射）
- DS 7.1 版本說明：強化單視角 3D 追蹤、提升 ReID 精度（見 [[DS710-RN]]）

## 八、範例設定檔

| 檔案 | 用途 |
|------|------|
| `config_tracker_NvDeepSORT.yml` | NvDeepSORT |
| `config_tracker_NvDCF_accuracy.yml` | NvDCF 精度優先 |
| `config_tracker_NvDCF_perf.yml` | NvDCF 效能優先 |
| `camInfo-01.yml` | 3D 追蹤相機資訊範例 |

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — 上游偵測
- [[DS800-PG-Gst-nvtracker]] — DS 8.0 版本（可對照）
- [[DS800-Troubleshooting]] — Tracker flickering bbox、VPI 128 路限制
