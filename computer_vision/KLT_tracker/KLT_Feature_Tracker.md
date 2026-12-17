---
title: KLT Feature Tracker
source: https://www.ri.cmu.edu/pub_files/pub3/tomasi_carlo_1991_1/tomasi_carlo_1991_1.pdf
author: Kanade, Lucas, Tomasi, Shi
published: 1991-01-01
created: 2026-07-03
description: KLT 特徵追蹤器：Lucas-Kanade 光流法 + Shi-Tomasi 角點偵測，金字塔實作處理大位移，適合嵌入式稀疏追蹤
categorization: computer_vision/KLT_tracker
tags:
  - KLT-tracker
  - optical-flow
  - Lucas-Kanade
  - Shi-Tomasi
  - feature-tracking
  - image-pyramid
  - computer-vision
  - CPP
  - opencv
  - SIMD
---

## 演算法定位

**Kanade–Lucas–Tomasi (KLT) Feature Tracker** 是電腦視覺經典的**稀疏特徵追蹤（Sparse Feature Tracking）**演算法，結合：

- **Shi-Tomasi 角點偵測**：選出「好追蹤」的特徵點
- **Lucas-Kanade 光流法**：追蹤特徵點在連續幀之間的位移

與 [[ByteTrack]] / [[Deep_Sort]] 的 bbox-level 追蹤不同，KLT 追蹤的是像素級**關鍵點**（角點、紋理豐富區域）。

---

## 三大核心假設

KLT 的數學推導建立在三個前提上：

| 假設 | 說明 |
|---|---|
| **亮度恆定（Brightness Constancy）** | 同一空間點在連續兩幀中灰階值不變 |
| **時間連續（Temporal Persistence）** | 幀間時間極短，位移微小，可用泰勒展開線性逼近 |
| **空間一致性（Spatial Coherence）** | 特徵點周圍小視窗（如 7×7）內所有像素有相同運動向量 |

---

## 特徵點選擇：Shi-Tomasi 準則

對影像 I 中的像素點，計算局部視窗 W 內的**光流結構張量（Structure Tensor）**：

$$G = \sum_{W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$

其中 $I_x, I_y$ 是影像梯度（偏微分）。

**Shi-Tomasi 選點準則：**

$$\min(\lambda_1, \lambda_2) > \theta$$

- $\lambda_1, \lambda_2$：矩陣 G 的兩個特徵值
- $\theta$：設定閾值
- 確保矩陣可逆，避免平坦區域或單一邊緣的孔徑問題（Aperture Problem）

---

## 追蹤：Lucas-Kanade 迭代最佳化

給定前後兩幀 I 與 J，為每個特徵點求位移向量 **d** = [dx, dy]ᵀ，最小化 SSD：

$$\epsilon(\mathbf{d}) = \sum_{W} \left[ J(\mathbf{x} + \mathbf{d}) - I(\mathbf{x}) \right]^2$$

利用一階泰勒展開線性逼近後，得到**正規方程（Normal Equation）**：

$$G \mathbf{d} = \mathbf{b}$$

其中：
$$\mathbf{b} = - \sum_{W} I_t \begin{bmatrix} I_x \\ I_y \end{bmatrix}, \quad I_t = J(\mathbf{x}) - I(\mathbf{x})$$

由於 G 只是 2×2 矩陣，可直接用克萊姆法則（Cramer's Rule）求逆。

當真實位移較大，需 Newton-Raphson 迭代法多次更新 **d** 直到收斂。

---

## 金字塔實作（Pyramidal KLT）

標準 LK 只能處理 1~2 像素的微小位移，引入影像金字塔處理大範圍運動：

```
建構高斯金字塔（3-4 層）
        │
        ▼
頂層（最低解析度）→ 粗估大位移
        │
        ▼ 位移 ×2 作為下一層初始值
中間層 → 細化
        │
        ▼
底層（原始解析度）→ 亞像素精度最終結果
```

Coarse-to-Fine 策略讓大位移（整圖縮小後看起來小）在頂層被捕捉，底層只需微調。

---

## C/C++ 與 Python 實作

### Python / OpenCV（快速上手）

```python
import cv2
import numpy as np

# 選取特徵點（Shi-Tomasi）
corners = cv2.goodFeaturesToTrack(
    prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=10)

# 光流追蹤（金字塔 LK）
next_pts, status, err = cv2.calcOpticalFlowPyrLK(
    prev_gray, curr_gray, corners, None,
    winSize=(21, 21), maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

# 只保留成功追蹤的點
good_new = next_pts[status == 1]
good_old = corners[status == 1]
```

### C/C++ 自行實作（嵌入式 / 無 OpenCV）

需要自行實作的核心元件：

| 元件 | 建議方法 |
|---|---|
| 影像梯度 | Scharr 或 Sobel 算子計算 Ix, Iy |
| 並行累加 | SIMD（SSE/AVX 或 ARM NEON）加速 G 與 b 的計算 |
| 亞像素採樣 | 雙線性插值（參見 [[warpAffine]]） |
| 2×2 矩陣求逆 | Cramer's Rule（克萊姆法則），避免矩陣庫依賴 |

```cpp
// 2×2 矩陣逆（Cramer's Rule）
// G = [[g00, g01], [g10, g11]]
float det = g00 * g11 - g01 * g10;
float inv_det = 1.0f / det;
// G^-1 = (1/det) * [[g11, -g01], [-g10, g00]]
float dx = inv_det * ( g11 * bx - g01 * by);
float dy = inv_det * (-g10 * bx + g00 * by);
```

---

## 適用場景

| 場景 | 是否適用 |
|---|---|
| 相機姿態估計（Visual Odometry） | ✅ 高效稀疏點追蹤 |
| 嵌入式低功耗追蹤 | ✅ 無需深度學習，純 CV |
| 特徵匹配初始化（SLAM） | ✅ 配合 ORB/BRIEF |
| 多目標追蹤（MOT） | ❌ 通常用 [[ByteTrack]] 等 bbox 方法 |
| 大遮擋或視角變化 | ❌ 光流假設被破壞 |

## 相關筆記

- [[warpAffine]] — 雙線性插值的底層實作
- [[Kalman_Filter]] — 可搭配 KLT 做運動預測平滑
