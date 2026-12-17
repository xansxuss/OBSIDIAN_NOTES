---
title: Deep SORT
source: https://arxiv.org/abs/1703.07402
author: Wojke et al.
published: 2017-03-21
created: 2026-11-05
description: Deep SORT 多目標追蹤：SORT + CNN 外觀特徵（Re-ID）+ 兩階段匹配，改善長期遮擋下的 ID 穩定性
categorization: computer_vision/Deep_Sort
tags:
  - Deep-SORT
  - multi-object-tracking
  - ReID
  - Kalman-filter
  - Hungarian-algorithm
  - cosine-distance
  - Mahalanobis-distance
  - object-tracking
---

## 背景與定位

Deep SORT（Deep Simple Online and Realtime Tracking）是 **SORT** 的改進版：

| 方法 | 特點 |
|---|---|
| SORT | [[Kalman_Filter]] + [[Hungarian_Algorithm]]，速度快但遮擋時 ID 丟失 |
| Deep SORT | SORT + **深度學習外觀特徵（Re-ID）**，大幅改善長時間遮擋的 ID 穩定性 |
| [[ByteTrack]] | 雙階段匹配取代 ReID，速度快且效果接近 Deep SORT |

核心目標：**在影片序列中為每個目標分配穩定且唯一的 ID，支援線上即時處理**。

---

## 主要組件

### (1) 偵測器（Detector）

- 輸入：單張影像
- 輸出：多個 bounding box + confidence score
- 常用 YOLOv8/Faster R-CNN；Deep SORT 只消耗偵測結果，不執行偵測

### (2) 外觀特徵提取（Appearance Feature Extraction / Re-ID）

使用 CNN 提取每個 bbox 的外觀特徵向量，以行人 Re-ID 資料集訓練。

特徵向量 L2 正規化：
$$f = \frac{f}{\|f\|_2}$$

讓相似目標在特徵空間距離更小，便於後續匹配。

### (3) 卡爾曼濾波器（Kalman Filter）

狀態向量（8 維 CV 模型）：
$$x = [u, v, \gamma, h, \dot{u}, \dot{v}, \dot{\gamma}, \dot{h}]^T$$

| 變數 | 說明 |
|---|---|
| u, v | bbox 中心座標 |
| γ = w/h | 長寬比 |
| h | 高度 |
| u̇, v̇, γ̇, ḣ | 各項速度 |

每幀執行 predict() → 提供預測 bbox 用於匹配（詳見 [[Kalman_Filter]]）。

### (4) 資料關聯（Data Association）

Deep SORT 採用**兩階段匹配**：

**第一階段：外觀距離匹配**
$$d_{\text{cos}}(f_i, f_j) = 1 - \frac{f_i \cdot f_j}{\|f_i\| \|f_j\|}$$

**第二階段：運動距離 Gating（馬氏距離）**
$$d_{\text{motion}}(i,j) = (z_j - \hat{z}_i)^T S_i^{-1} (z_j - \hat{z}_i)$$

超過 Mahalanobis 門檻的配對直接排除（[[Mahalanobis_distance]]）。

匹配求解使用 [[Hungarian_Algorithm]]（O(n³)）。

### (5) 軌跡管理（Track Management）

| 狀態 | 說明 |
|---|---|
| Tentative | 新建 track，需連續幾幀匹配才確認 |
| Confirmed | 有效追蹤軌跡 |
| Deleted | 超過 max_age 未匹配，刪除 |

關鍵參數：
- `max_age`：允許幾幀未匹配
- `n_init`：新 track 需要幾幀才轉為 confirmed

---

## 完整流程

```
影像輸入
  │
  ▼
偵測器（YOLO）→ bbox + confidence
  │
  ├─► CNN 外觀特徵提取 → appearance feature vector
  │
  ▼
卡爾曼預測 → 預測每個 track 的下一幀 bbox
  │
  ▼
第一輪匹配：外觀距離 + Mahalanobis gating → 匈牙利
  │
  ▼
第二輪匹配：IoU + motion gating → 未匹配 track/detection
  │
  ▼
軌跡管理（建立/更新/刪除）
  │
  ▼
下一幀
```

![[Deep_SORT流程圖.png]]

---

## 核心公式整理

```
卡爾曼預測：  x(t|t-1) = F · x(t-1|t-1)
            P(t|t-1) = F · P · Fᵀ + Q

餘弦距離：   d_cos = 1 - (fi · fj) / (‖fi‖ ‖fj‖)

運動 Gating：d_motion = (zj − ẑi)ᵀ Si⁻¹ (zj − ẑi)

匈牙利匹配：最小化總成本的一對一最優指派
```

---

## 優缺點

**優點：**
- 長時間遮擋可維持 ID（有 Re-ID 保底）
- 線上即時處理，每幀一次更新
- 偵測器與特徵模型可自由替換

**缺點：**
- Re-ID 網路增加延遲，不適合嵌入式部署
- Re-ID 需要專用訓練資料
- 不如 [[ByteTrack]] 適合大規模多人場景

## 相關筆記

- [[ByteTrack]] — 不需 Re-ID 的後繼改進
- [[Kalman_Filter]] — 狀態預測數學
- [[Hungarian_Algorithm]] — 指派問題求解
- [[Mahalanobis_distance]] — 運動 gating 距離計算
