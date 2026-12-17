---
title: Mahalanobis Distance
source: https://en.wikipedia.org/wiki/Mahalanobis_distance
author: P. C. Mahalanobis
published: 1936-01-01
created: 2026-11-05
description: 馬氏距離：考慮共變異矩陣的統計距離，用於異常偵測（PaDiM）與 MOT 運動 gating（Deep SORT）
categorization: computer_vision/Mahalanobis_distance
tags:
  - Mahalanobis-distance
  - anomaly-detection
  - PaDiM
  - Deep-SORT
  - statistics
  - covariance
  - python
  - numpy
---

## 核心公式

馬氏距離（Mahalanobis Distance）計算資料點 **x** 與分布 (μ, Σ) 的距離：

$$D_M(\mathbf{x}) = \sqrt{(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})}$$

- **μ**：分布的均值向量
- **Σ**：共變異矩陣（Covariance Matrix）
- **Σ⁻¹**：共變異矩陣的逆矩陣，表示「各方向的信賴度」

當 Σ = I（單位矩陣）時，馬氏距離退化為歐幾里得距離。

---

## 直覺理解

### 1. 考慮方向差異
若資料在某方向分散很大，那方向的距離會被**縮小**（大家都偏那樣，算正常）。

### 2. 對相關性敏感
當 x 與 y 維度高度相關，馬氏距離沿「真正偏離的方向」計算，而非像歐幾里得距離那樣各維度獨立。

### 3. 異常值偵測
在符合高斯分布的資料中，馬氏距離等效於「這個點在分布裡有多不正常」，適合抓 outlier。

---

## 應用場景

### 異常偵測（Anomaly Detection）

**PaDiM（Patch Distribution Modeling）**：
- 在每個像素位置上建立多維高斯分布（μ, Σ）
- 測試圖片中每個 patch 的特徵向量 x 用馬氏距離計算異常分數
- 距離越大 = 越異常 = 越可能是瑕疵

類似方法：FastFlow、WinCLIP、EfficientAD 也廣泛使用馬氏距離作為異常分數。

### MOT 運動 Gating（Deep SORT）

在 [[Deep_Sort]] 的資料關聯中，用馬氏距離限制配對範圍：

$$d_{\text{motion}}(i,j) = (\mathbf{z}_j - \hat{\mathbf{z}}_i)^T \mathbf{S}_i^{-1} (\mathbf{z}_j - \hat{\mathbf{z}}_i)$$

- **z_j**：偵測框的量測值
- **ẑ_i**：[[Kalman_Filter]] 預測的量測值
- **S_i**：創新協方差矩陣（量測不確定性）

超過門檻的配對直接排除，避免跨場景的錯誤指派。

---

## Python 實作

```python
import numpy as np

def mahalanobis(x, mean, cov):
    """
    計算 x 與分布 (mean, cov) 之間的馬氏距離
    
    Args:
        x:    資料點, shape (d,)
        mean: 分布均值, shape (d,)
        cov:  共變異矩陣, shape (d, d)
    Returns:
        float: 馬氏距離
    """
    diff = x - mean
    inv_cov = np.linalg.inv(cov)
    return np.sqrt(diff.T @ inv_cov @ diff)

# 多維特徵示例
x    = np.array([1.2, 2.3])
mean = np.array([1.0, 2.0])
cov  = np.array([[1.0, 0.2],
                 [0.2, 0.5]])

print(f"馬氏距離: {mahalanobis(x, mean, cov):.4f}")
```

### 效能優化版（批次計算）

```python
def mahalanobis_batch(X, mean, cov):
    """X: shape (N, d)"""
    diff = X - mean          # (N, d)
    inv_cov = np.linalg.inv(cov)
    # einsum: 每行 diff[i] @ inv_cov @ diff[i].T
    return np.sqrt(np.einsum('ij,jk,ik->i', diff, inv_cov, diff))
```

---

## 與歐幾里得距離對比

| 特性 | 歐幾里得距離 | 馬氏距離 |
|---|---|---|
| 量綱影響 | 受影響（需正規化） | 無影響 |
| 相關性考慮 | 否 | 是（透過 Σ） |
| 異方差 | 無法處理 | 自動補正 |
| 計算成本 | O(d) | O(d²) |

## 相關筆記

- [[Deep_Sort]] — 馬氏距離用於運動 gating
- [[Kalman_Filter]] — 提供創新協方差矩陣 S
- [[Hungarian_Algorithm]] — 馬氏距離作為成本矩陣輸入
