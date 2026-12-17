---
title: ByteTrack
source: https://arxiv.org/abs/2110.06864
author: Zhang et al.
published: 2021-10-13
created: 2026-11-05
description: ByteTrack 多目標追蹤演算法：雙階段高低分框匹配策略，取代 ReID 的高效 MOT 方法
categorization: computer_vision/ByteTrack
tags:
  - ByteTrack
  - multi-object-tracking
  - MOT
  - Hungarian-algorithm
  - Kalman-filter
  - object-detection
  - YOLO
  - 多目標追蹤
  - Kalman_Filter
  - IoU
  - SORT
---

## 核心觀念

ByteTrack 的突破在於**保留全部偵測框（高分 + 低分）**，而非只用高信心框：

- 高分框（high score）= 確定的觀測，直接用於第一輪匹配
- 低分框（low score）= 雜訊中可能仍有效的觀測，用於第二輪補洞

大多數 Tracker（[[SORT]]、[[Deep_Sort]]）第一步就砍掉低分框，ByteTrack 反其道而行。

---

## 完整流程

### 1 — 偵測輸入：分兩個門檻

```
high_det  = score > high_thresh     # 高品質偵測
low_det   = low_thresh < score < high_thresh  # 含雜訊偵測
```

### 2 — 第一輪：高分框 × Active Tracks（匈牙利演算法）

- 配對成功 → 更新 track
- 未配對 track → 等待第二輪

### 3 — 第二輪：低分框 × 未配對 Tracks

- 給 Tracker 一次「復活機會」
- 有效抑制遮擋、模糊造成的 ID 丟失
- 此為 ByteTrack 最關鍵的創新點

### 4 — 更新與生命週期管理

| 情況 | 動作 |
|---|---|
| 任何一輪配對到 | 更新 track（bbox + score） |
| 高分框未配對 | 開新 track |
| track 長期未配對 | 超過 max_age → remove |

### 5 — 輸出：只輸出高分匹配結果

即使低分框幫助維持了 ID，最終輸出只給高分匹配軌跡，避免輸出垃圾偵測。

---

## 資料流動圖（文字版）

```
YOLO 偵測框（好壞混一起）
        │
        ▼
  高分框 high_det ──────────► 第一輪匈牙利 ◄─── Active Tracks
                                    │
                        配對成功 ◄──┤──► 未配對 Tracks
                                    │
        低分框 low_det ─────────► 第二輪匈牙利（補洞）
                                    │
                                    ▼
                               輸出：只給高分結果
```

![[ByteTrack_資料流動圖.png]]

---

## ByteTrack vs SORT vs DeepSORT

| 方法 | 特點 | 適合場景 |
|---|---|---|
| SORT | 極快極簡，遮擋時 ID 丟失 | 無遮擋場景 |
| [[Deep_Sort]] | ReID + Kalman，ID 穩定但速度慢 | 長時間遮擋 |
| ByteTrack | 雙階段匹配取代 ReID，效果≈DeepSORT 速度≈SORT | 嵌入式、多人、即時 |

詳細比較（含 IoU 維度）：

| 項目 | SORT | DeepSORT | ByteTrack |
|---|---|---|---|
| 關聯策略 | IoU | IoU + Re-ID 特徵 | IoU（高+低置信度） |
| Re-ID 模型 | 不需要 | 需要 | 不需要 |
| 速度 | 快 | 較慢 | 快 |
| 遮擋處理 | 差 | 較好 | 好 |
| ID Switch | 多 | 少 | 少 |

---

## 實際應用（YOLO 整合）

ByteTrack 本身不做偵測，通常與偵測模型搭配：

- **[[YOLOV8]]** + ByteTrack（Ultralytics 內建支援）
- **[[YOLO]]** 系列 + ByteTrack（主流組合）
- 任何輸出 bounding box + confidence score 的偵測器均可

```python
# Ultralytics YOLO + ByteTrack 範例
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# 使用 ByteTrack 進行追蹤
results = model.track(source="video.mp4", tracker="bytetrack.yaml")
```

---

## 優缺點

| 面向 | 說明 |
|---|---|
| **優點** | 不需要 Re-ID 特徵提取、速度快、遮擋場景表現好 |
| **缺點** | 純依賴 IoU，外觀相似目標在長時間遮擋後仍可能 ID 混淆 |
| **改進方向** | 結合 Re-ID 特徵（如 BoT-SORT、StrongSORT）可進一步降低 ID Switch |

---

## 關鍵設計哲學

1. **不需 ReID**：用更聰明的資料流代替昂貴外觀特徵
2. **低分框保留**：目標短暫 occlusion 不會失聯
3. **輸出乾淨**：低分資訊只用於維持，不出現在最終輸出
4. 本質仍是 [[SORT]]，配合 [[Kalman_Filter]] + [[Hungarian_Algorithm]]

## 延伸閱讀

- [[Strack]] — ByteTrack 的追蹤單元實作
- [[Kalman_Filter]] — 狀態預測與更新原理
- [[Hungarian_Algorithm]] — 最優指派問題求解
- [[Deep_Sort]] — 加入 ReID 的前代 Tracker
