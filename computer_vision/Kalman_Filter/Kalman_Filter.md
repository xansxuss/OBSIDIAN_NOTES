---
title: Kalman Filter
source: https://www.kalmanfilter.net/
author: R.E. Kalman
published: 1960-01-01
created: 2026-11-05
description: 卡爾曼濾波器原理與實作：遞迴狀態估計，預測/更新兩步驟，適用於 MOT、SLAM、感測器融合
categorization: computer_vision/Kalman_Filter
tags:
  - Kalman-filter
  - state-estimation
  - MOT
  - object-tracking
  - sensor-fusion
  - python
  - CPP
  - Eigen
---

## 核心哲學

卡爾曼濾波假設世界有兩種不確定來源：

1. **系統雜訊（Process Noise）**：物體動作不穩定、加速度變動、速度抖動
2. **量測雜訊（Measurement Noise）**：感測器誤差（YOLO 偵測偏移、IMU bias）

濾波器在這兩者之間做加權最佳化，選出「目前世界最可能的狀態」。

---

## 系統模型

線性動態系統由兩個方程式決定：

### 狀態轉移方程式（世界怎麼運動）

$$\mathbf{x}_k = \mathbf{F} \mathbf{x}_{k-1} + \mathbf{B} \mathbf{u}_k + \mathbf{w}_k, \quad \mathbf{w}_k \sim \mathcal{N}(0, \mathbf{Q})$$

匀速模型（Constant Velocity）的 F 矩陣（dt = 1 frame）：

$$F = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

狀態向量 x = [cx, cy, vx, vy]。

### 觀測方程式（感測器怎麼看世界）

$$\mathbf{z}_k = \mathbf{H} \mathbf{x}_k + \mathbf{v}_k, \quad \mathbf{v}_k \sim \mathcal{N}(0, \mathbf{R})$$

YOLO 只量測位置，H 矩陣：

$$H = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}$$

---

## 遞迴流程：Predict → Update

### A. 預測步驟（Predict）

```
狀態預測：  x(t|t-1) = F · x(t-1|t-1)
協方差預測：P(t|t-1) = F · P(t-1|t-1) · Fᵀ + Q
```

P 代表「我對自己預測的不確定程度」，越大越不確定。

### B. 更新步驟（Update）

```
創新：       y(t) = z(t) − H · x(t|t-1)
創新協方差： S(t) = H · P(t|t-1) · Hᵀ + R
卡爾曼增益： K(t) = P(t|t-1) · Hᵀ · S(t)⁻¹
更新狀態：   x(t|t) = x(t|t-1) + K(t) · y(t)
更新協方差： P(t|t) = (I − K(t) · H) · P(t|t-1)
```

**卡爾曼增益的意涵：**
- R 大（量測不準）→ K 小 → 較信任模型預測
- Q 大（模型不準）→ K 大 → 較信任感測器量測

---

## 完整矩陣流程圖

```
┌──────────────────────────────────────┐
│   上一幀最佳估計 x(t-1|t-1), P(t-1|t-1) │
└───────────────┬──────────────────────┘
                │ 【Predict】
                ▼
┌────────────────────────────────────────┐
│ x(t|t-1) = F · x(t-1|t-1)              │
│ P(t|t-1) = F · P(t-1|t-1) · Fᵀ + Q    │
└──────────────┬─────────────────────────┘
               │
               │ 感測量測 z(t) (YOLO bbox)
               │ 【Update】
               ▼
┌────────────────────────────────────────┐
│ y(t) = z(t) − H · x(t|t-1)            │
│ S(t) = H · P · Hᵀ + R                 │
│ K(t) = P · Hᵀ · S⁻¹                   │
│ x(t|t) = x(t|t-1) + K · y(t)          │
│ P(t|t) = (I − K·H) · P(t|t-1)         │
└────────────────────────────────────────┘
```

---

## Python 實作（2D 位置 + 速度）

```python
import numpy as np

dt = 1.0  # 時間間隔（1 frame）

x = np.array([0, 0, 1, 1], dtype=float)  # 初始狀態 [x, y, vx, vy]
P = np.eye(4) * 500                        # 初始不確定性

# 狀態轉移矩陣（匀速模型）
F = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])

# 觀測矩陣（只量測位置）
H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]])

Q = np.eye(4) * 0.01   # 過程噪聲
R = np.eye(2) * 1.0    # 量測噪聲

for z in measurements:
    # Predict
    x = F @ x
    P = F @ P @ F.T + Q

    # Update
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    x = x + K @ (z - H @ x)
    P = (np.eye(4) - K @ H) @ P
```

---

## C++ 實作（Eigen 矩陣庫）

```cpp
#include <Eigen/Dense>
#include <iostream>
#include <vector>

int main() {
    double dt = 1.0;

    Eigen::Vector4d x(0, 0, 1, 1);           // [x, y, vx, vy]
    Eigen::Matrix4d P = Eigen::Matrix4d::Identity() * 500;
    Eigen::Matrix4d F;
    F << 1, 0, dt, 0,
         0, 1,  0, dt,
         0, 0,  1,  0,
         0, 0,  0,  1;
    Eigen::Matrix<double,2,4> H;
    H << 1, 0, 0, 0,
         0, 1, 0, 0;
    Eigen::Matrix4d Q = Eigen::Matrix4d::Identity() * 0.01;
    Eigen::Matrix2d R = Eigen::Matrix2d::Identity();

    for (auto& z : measurements) {
        // Predict
        x = F * x;
        P = F * P * F.transpose() + Q;

        // Update
        Eigen::Matrix2d S = H * P * H.transpose() + R;
        Eigen::Matrix<double,4,2> K = P * H.transpose() * S.inverse();
        x = x + K * (z - H * x);
        P = (Eigen::Matrix4d::Identity() - K * H) * P;
    }
}
```

---

## 在 MOT 中的作用

```
YOLO → Bounding box
Kalman → 預測下一幀框（遮擋時仍能預測）
Hungarian → 匹配哪個框屬於哪個 track
```

| 功能 | 說明 |
|---|---|
| 漏幀補償 | YOLO 漏偵測時仍能預測 bbox |
| 平滑抖動 | 消除偵測框的 jitter |
| 速度向量 | 提供速度資訊作為匹配權重 |
| Gating | 超過馬氏距離門檻直接排除配對 |

詳見進階：[[Kalman_Filter_CV_CA]]（匀速 CV vs 匀加速 CA 模型比較）

## 相關筆記

- [[Kalman_Filter_CV_CA]] — CV（8D）vs CA（10D）模型實作比較
- [[ByteTrack]] — Kalman 在 MOT 中的應用
- [[Deep_Sort]] — 8D 狀態向量 Kalman 設計
- [[Mahalanobis_distance]] — Gating 使用的距離指標
