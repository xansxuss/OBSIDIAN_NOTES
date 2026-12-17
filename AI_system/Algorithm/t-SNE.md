---
title: t-SNE：以鄰居機率保留局部結構的降維視覺化
source: https://jmlr.org/papers/v9/vandermaaten08a.html
author: Laurens van der Maaten
published: 2008-11-01
created: 2026-10-21
description: 說明 t-SNE 如何用高維 Gaussian、低維 Student-t 與 KL 散度，把高維鄰居關係排列到 2D/3D。
categorization: AI_system/Algorithm
tags:
  - t-SNE
  - 降維
  - 資料視覺化
  - manifold-learning
  - embedding
  - KL-divergence
---

## 核心概念

- t-SNE 不是單純把高維資料「壓扁」，而是在低維空間**重新安排點的位置，讓鄰居關係盡量與高維一致**。
- 類比物理模擬：每個點是粒子，彼此有吸引力與排斥力。
- 適用資料：人臉 embedding（512 維）、CLIP embedding（512/768 維）、word embedding（300～1000 維）等。

## 整體流程

1. 在高維空間，用 Gaussian 把距離轉成**鄰居機率** $p_{ij}$。
2. 把點隨機放到 2D/3D。
3. 在低維空間，用 Student-t 計算鄰居機率 $q_{ij}$。
4. 以 gradient descent 最小化 $KL(P\|Q)$，讓 $Q$ 逼近 $P$。

## 步驟一：高維鄰居機率（Gaussian）

點 $i$ 把點 $j$ 當作鄰居的機率：

$$
p_{j|i} =
\frac{\exp\left(-\frac{\|x_i-x_j\|^2}{2\sigma_i^2}\right)}
{\sum_{k \ne i}\exp\left(-\frac{\|x_i-x_k\|^2}{2\sigma_i^2}\right)}
$$

### Gaussian kernel：距離 → 相似度

- 分子 $\exp(-\|x_i-x_j\|^2 / 2\sigma_i^2)$ 即 Gaussian kernel。
- 距離 0 → 值為 1；距離越大 → 值越小；很遠 → 趨近 0。
- 直覺：以 $x_i$ 為中心的一圈「模糊光暈」，越靠近越亮。

### 分母：正規化

- 讓所有機率加總為 1：$\sum_j p_{j|i}=1$。
- 即 `p(j|i) = similarity(i,j) / total_similarity(i,*)`，表示「在所有候選鄰居中，j 的相對權重」。

### $\sigma_i$：每個點各有自己的尺度

資料密度不同，所以每個點的 $\sigma_i$ 都不同：

| 區域 | 問題 | $\sigma_i$ 的調整 |
| --- | --- | --- |
| 稀疏區域 | 距離遠、$\sigma$ 太小 → 機率趨近 0 | 要**變大** |
| 密集區域 | 點很多很近、$\sigma$ 太大 → 所有人都像鄰居 | 要**變小** |

t-SNE 會調整 $\sigma_i$ 使每個點的 **perplexity** 固定。perplexity 可粗略理解為「有效鄰居數」，例如 perplexity = 30 約表示每個點有 30 個左右的鄰居。

> [!note] 補充：對稱化
> 實作上會把條件機率對稱化成聯合機率 $p_{ij} = \frac{p_{j|i}+p_{i|j}}{2N}$（$N$ 為資料點數），後面的 KL 散度使用的就是 $p_{ij}$。

### 這個式子在建什麼

- 它在建構一張**機率圖**：`xi → xj : p(j|i)`，描述高維流形的局部幾何。
- t-SNE 不在意 $x_i$、$x_j$ 的實際距離，只在意「$x_i$ 認為誰是鄰居」。
- 比喻：每個點在問「在我眼裡誰是朋友？」，t-SNE 要找一個 2D 空間，讓大家的朋友圈盡量保持不變。

## 步驟二：低維鄰居機率（Student-t）

$$
q_{ij} =
\frac{(1 + \|y_i - y_j\|^2)^{-1}}
{\sum_{k \ne l}(1 + \|y_k - y_l\|^2)^{-1}}
$$

| 空間 | kernel | 距離變大時的衰減 |
| --- | --- | --- |
| 高維 | Gaussian：$\exp(-d^2)$ | 很快趨近 0 |
| 低維 | Student-t：$1/(1+d^2)$ | 很慢（**heavy tail**） |

- heavy tail 讓遠距離的點不會被壓得太近，等於遠點之間有更強的排斥力。
- 這是對 **crowding problem（擁擠問題）** 的解法，結果是：同群緊密、不同群拉開。

## 步驟三：目標函數（KL 散度）

$$
KL(P \,\|\, Q) = \sum_{i \ne j} p_{ij} \, \log \frac{p_{ij}}{q_{ij}}
$$

- $p_{ij}$：高維鄰居機率；$q_{ij}$：低維鄰居機率。
- KL 越小 → 低維排列越忠實保留高維結構；KL 越大 → 鄰居關係被破壞。
- 三個式子的組合就是 t-SNE 的核心：高維 Gaussian $p_{ij}$ + 低維 Student-t $q_{ij}$ + KL 作為損失函數。

## 解讀圖形時的注意事項

- t-SNE **非常偏重局部結構**：在意近鄰，不太在意遠距離。
- 所以會看到漂亮的 cluster，但 **cluster 之間的距離沒有物理意義**；例如「A 比 B 更靠近 C」通常不能當結論。
- 缺點：速度慢、全域結構容易失真、每次執行結果不同（隨機初始化）。

## 延伸：embedding 與球面幾何

- ArcFace、CLIP、FaceNet 這類 embedding 通常會做 L2 normalization：

$$\|x\| = 1$$

- 這代表所有點落在**高維球面**上，t-SNE 等於在做 `sphere manifold → 2D map`。
- 個人推測（待驗證）：高維球面本身就容易產生 cluster 錯覺，所以看到的 cluster 未必全是模型學到的。
- 延伸主題：sphere packing、E8 lattice、Leech lattice、錯誤更正碼；共同問題是「高維空間如何放最多彼此分離的向量」，與 embedding 的可分性、容量、泛化能力有關。
- 比喻：t-SNE / UMAP 像把地球攤平成世界地圖，地圖好看，但地球其實是彎的。

## 為什麼現在常改用 UMAP

- UMAP 速度較快、可處理較大資料集。
- UMAP 假設資料在 Riemannian manifold 上，並嘗試保留拓撲結構。
- 詳見 [[UMAP]]。

## 相關筆記

- [[UMAP]]
- [[Manifold_Hypothesis]]
- [[潛空間]]
- [[Dot_Product]]
