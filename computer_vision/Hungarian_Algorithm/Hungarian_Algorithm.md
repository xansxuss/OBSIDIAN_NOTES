---
title: Hungarian Algorithm
source: https://en.wikipedia.org/wiki/Hungarian_algorithm
author: Kuhn, H.W. / Munkres, J.
published: 1955-01-01
created: 2026-11-05
description: 匈牙利演算法：解決最小成本指派問題的經典 O(n³) 演算法，MOT 中用於 track 與 detection 的最優匹配
categorization: computer_vision/Hungarian_Algorithm
tags:
  - Hungarian-algorithm
  - assignment-problem
  - combinatorial-optimization
  - multi-object-tracking
  - MOT
  - scipy
  - python
---

## 問題定義

匈牙利演算法（Hungarian Algorithm）解決**指派問題（Assignment Problem）**：

給定 n×n 成本矩陣 C，找一個排列 π 使總成本最小：

$$\min \sum_{i=1}^{n} c_{i, \pi(i)}$$

其中每個工人只做一個工作，每個工作只分配給一個工人。

**在 MOT（多目標追蹤）中的應用**：
- 工人 = active tracks（[[ByteTrack]]、[[Deep_Sort]] 中的現有軌跡）
- 工作 = 當前幀偵測框（detections）
- 成本 = 1 − IoU 或馬氏距離（[[Mahalanobis_distance]]）

---

## 演算法步驟

### 1. 行減法
每行減去該行最小值 → 每行至少有一個零

### 2. 列減法
每列減去該列最小值 → 每列至少有一個零

### 3. 建立初始匹配
嘗試選擇零元素，使每行每列最多選一個（最大匹配）

### 4. 覆蓋所有零
用最少行+列覆蓋所有零：
- 覆蓋數 = n → 匹配完成
- 覆蓋數 < n → 進行調整

### 5. 矩陣調整
找到未覆蓋區域最小值 m：
- 未覆蓋元素 -= m
- 兩條覆蓋線交叉處 += m

重複步驟 3-5 直到匹配數 = n

---

## 時間複雜度

$$O(n^3)$$

實務上對幾十至幾百個 track/detection 的場景完全夠用（MOT 每幀通常 n < 100）。

---

## Python 實作

### 使用 scipy（推薦）

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

# 成本矩陣：track × detection 的 1-IoU
cost_matrix = np.array([[4, 2, 8],
                         [2, 3, 7],
                         [3, 1, 6]])

row_ind, col_ind = linear_sum_assignment(cost_matrix)

print("匹配結果:", list(zip(row_ind, col_ind)))
print("最小成本:", cost_matrix[row_ind, col_ind].sum())
# 輸出: 匹配結果: [(0,1), (1,0), (2,2)], 最小成本: 11
```

`linear_sum_assignment` 是 scipy 中匈牙利演算法的實作，時間複雜度 O(n³)。

### 最大化版本

將收益矩陣取負號即可：

```python
# 最大化 IoU 匹配
iou_matrix = compute_iou(tracks, detections)  # shape: [n_tracks, n_dets]
row_ind, col_ind = linear_sum_assignment(-iou_matrix)
```

---

## MOT 中的典型使用方式

```python
# ByteTrack 第一輪匹配（高分框 × Active Tracks）
iou_dist = 1 - iou_matrix(tracks, high_dets)
row_ind, col_ind = linear_sum_assignment(iou_dist)

matched = []
for r, c in zip(row_ind, col_ind):
    if iou_dist[r, c] < threshold:
        matched.append((r, c))  # 有效匹配
    # 否則視為未匹配
```

---

## 演算法示意圖

![[匈牙利演算法步驟圖.png]]

---

## 小結

- 解決「二分圖中最小成本完美匹配」問題
- 核心操作：減行減列 → 覆蓋零 → 矩陣調整
- 可最小化成本（預設），或取負最大化收益
- [[ByteTrack]] 與 [[Deep_Sort]] 均依賴此演算法做 track-detection 指派

## 相關筆記

- [[ByteTrack]] — 兩階段匈牙利匹配
- [[Deep_Sort]] — 外觀 + 運動距離結合匈牙利
- [[Kalman_Filter]] — 提供預測 bbox 用於計算匹配成本
- [[Mahalanobis_distance]] — Deep SORT 中的運動 gating 距離
