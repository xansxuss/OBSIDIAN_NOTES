---
title: Dot Product（點積）
source: https://en.wikipedia.org/wiki/Dot_product
author:
published:
created: 2026-10-06
description: 向量點積的代數定義、幾何意義與在 AI/ML 中的核心應用場景整理。
categorization: AI_system/Algorithm/math
tags:
  - Dot_Product
  - 線性代數
  - 向量
  - Transformer
  - Attention
  - Cosine_Similarity
---

在機器學習中，無論是計算 Cosine Similarity、神經網路的權重加總，還是 Transformer 的 Attention 機制，點積都是最核心的底層運算。

## 1. 代數定義（Algebraic Definition）

假設有兩個 $n$ 維向量 $\mathbf{a}$ 與 $\mathbf{b}$：

$$\mathbf{a} = [a_1, a_2, \dots, a_n], \quad \mathbf{b} = [b_1, b_2, \dots, b_n]$$

點積運算：

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \dots + a_nb_n$$

在程式碼中（NumPy）：`np.dot(a, b)` 或 `a @ b`。

## 2. 幾何意義（Geometric Significance）

從幾何角度，點積與向量夾角 $\theta$ 的關係：

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \|\mathbf{b}\| \cos(\theta)$$

| 值 | 意義 |
| --- | --- |
| 正值 | 兩向量方向大致相同（$\theta < 90°$） |
| 零 | 兩向量**正交（Orthogonal）**，彼此垂直 |
| 負值 | 兩向量方向大致相反（$\theta > 90°$） |

> **工程師視角：** 點積本質上是衡量「一個向量在另一個向量方向上的**投影量**」乘上該向量的長度。

## 3. 與 Cosine Similarity 的關係

Cosine Similarity 把長度因素消除，只保留方向資訊：

$$\text{cosine\_sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$$

- 值域 $[-1, 1]$，與向量長度無關。
- Embedding 通常經過 L2 normalization（$\|\mathbf{x}\|=1$），此時 Cosine Similarity = Dot Product。
- ArcFace、CLIP、FaceNet 等都在 L2-normalized 空間計算相似度。

## 4. 工程應用場景

| 應用領域 | 具體用途 |
| --- | --- |
| **推薦系統** | 計算 User Embedding 與 Item Embedding 的相似度 |
| **神經網路** | 全連接層（Linear Layer）：$y = \sigma(\mathbf{w} \cdot \mathbf{x} + b)$ |
| **自然語言處理** | Scaled Dot-Product Attention：計算 Query 與 Key 的相關性分數 |
| **電腦圖學** | 計算光線與表面法向量夾角，決定陰影與亮度 |

### Scaled Dot-Product Attention（Transformer）

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

除以 $\sqrt{d_k}$ 是為了避免高維度時點積值過大導致 softmax 梯度消失。

## 5. 實作範例（Python/NumPy）

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# 方式一：np.dot
dot_product = np.dot(a, b)

# 方式二：@ 運算子（推薦，語法簡潔）
dot_product_alt = a @ b

print(f"點積結果: {dot_product}")  # 1*4 + 2*5 + 3*6 = 32

# Cosine Similarity
cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"Cosine Similarity: {cos_sim:.4f}")
```

## 相關筆記

- [[t-SNE]]
- [[UMAP]]
- [[Distribution_Focal_Loss]]
