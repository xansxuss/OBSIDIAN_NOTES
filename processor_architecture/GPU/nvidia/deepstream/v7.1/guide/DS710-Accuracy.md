---
title: DeepStream 7.1 Accuracy Tuning Tools
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Accuracy.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 精度調校：PipeTuner 自動調參（Developer Preview）與手動調整 MOT 追蹤器參數的效果對照表。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - PipeTuner
  - Accuracy
  - MOT
---

# DeepStream 7.1 Accuracy Tuning Tools

## 一、自動 vs 手動

| 方式 | 流程 | 優點 | 缺點 | 需求 |
|------|------|------|------|------|
| **PipeTuner 自動** | 準備資料集與管線初始設定 → 註冊參數與搜尋範圍 → 啟動自動搜尋最高 KPI | 不需深入理解管線；系統性搜尋 | 需數小時（依迭代數、資料量、硬體） | 含 ground truth 的代表性資料集、管線、模型、參數範圍 |
| **手動** | 讀文件理解參數 → 啟發式 / 隨機調整 → 多次比對 | 專家可很快 | 修一個情境可能讓別的退步；高維搜尋不實際，多半次佳 | 深入了解管線與參數 |

## 二、PipeTuner（DS 7.0 起，Developer Preview）

| 項目 | 說明 |
|------|------|
| 資料集 | 自有影片 + BBox 與物件 ID 標註；解析度與部署相同、代表實際場景、每段約 **1~2 分鐘** |
| 模型 | PGIE 偵測模型；NvDCF_accuracy / NvDeepSORT 另需 Re-ID 模型（TAO、NGC 或自訂 ONNX） |
| 容器 | PipeTuner 與 DeepStream 容器（NGC） |
| KPI | **HOTA**、**MOTA**、**IDF1** |

流程：下載容器 → 下載範例資料 → 依格式準備資料集並更新設定 → 啟動調參 → 取得最佳參數 → 部署

每次迭代：

```
ParamSearch（提出參數，首輪隨機）→ PipeExec（執行管線產生 metadata）→ PipeEval（與資料集比對算 KPI）
        ↑_______________________ 直到 KPI 收斂或達最大 epoch ______________________|
```

## 三、手動調整 MOT 參數

| 類別 | 參數 | 效果 |
|------|------|------|
| 視覺特徵 | `useColorNames`、`useHog` | 特徵通道越多越準，但耗運算 |
| 特徵尺寸 | `featureImgSizeLevel`（1~5） | 每通道像素 12×12 ~ 48×48，越大越細緻越耗 |
| 搜尋區 | `searchRegionPaddingScale` | 越大越不易跟丟，但目標像素占比被稀釋 |
| 偵測間隔 | `interval`（PGIE） | 降低偵測頻率省時間；NvDCF 容忍度高 |
| 幀尺寸 | `tracker-width/height` | 越小越快但可能降精度；1080p 來源建議 ≥ 960×544 |
| 建立目標 | `minDetectorConfidence` | 調高濾掉低信心誤偵 |
| 建立目標 | `minIouDiff4NewTarget` | 調低減少同物件重複軌跡 |
| 延遲啟用 | `probationAge`、`earlyTerminationAge` | 調高 probation / 調低 early termination → 建立更嚴格 |
| Shadow tracking | `minTrackerConfidence` | 追蹤輸出信心門檻 |
| Shadow tracking | `maxShadowTrackingAge` | 越大越能長時間遺失後重新關聯，但耗記憶體與運算 |
| Kalman | `processNoiseVar4Loc/Size/Vel` | 越大越不信任預測，適合劇烈運動 |
| Kalman | `measurementNoiseVar4Detector/Tracker` | detector 雜訊小 → 偏信偵測結果 |
| 配對候選 | `minMatchingScore4Overall/SizeSimilarity/Iou/VisualSimilarity` | 成為配對候選的門檻 |
| 配對權重 | `matchingScoreWeight4VisualSimilarity/SizeSimilarity/Iou` | 各線索在總分的權重 |
| 濾波器學習 | `filterLr` | 越大越適應外觀變化，但易學到背景而漂移 |
| 濾波器學習 | `filterChannelWeightsLr` | 通道權重學習速度，比照 `filterLr` |
| 濾波器學習 | `gaussianSigma` | 越小越貼合但可能過擬合；越大判別力下降 |

## 四、建議

- NvDCF 優先**加大偵測 interval**，而不是降低追蹤精度設定
- 1080p 來源 tracker 解析度 ≥ 960×544
- 誤偵多：調高 `probationAge`、調低 `earlyTerminationAge`，或調高 `minDetectorConfidence`
- 要穩定：加大 `maxShadowTrackingAge`（注意記憶體）
- 系統性搜尋用自動調參；手動只適合小範圍針對性調整

## 相關筆記

- [[DS710-PG-Gst-nvtracker]]
- [[DS710-TS-01-Troubleshooting]] — Tracker 問題
