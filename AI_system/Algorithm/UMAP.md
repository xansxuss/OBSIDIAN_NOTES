---
title: UMAP：Uniform Manifold Approximation and Projection
source: https://arxiv.org/abs/1802.03426
author: Leland McInnes, John Healy, James Melville
published: 2018-02-09
created: 2026-10-21
description: 以流形假設與模糊拓撲圖為基礎的降維演算法，並與 t-SNE 比較速度與全域結構保留。
categorization: AI_system/Algorithm
tags:
  - UMAP
  - 降維
  - 資料視覺化
  - manifold-learning
  - 模糊拓撲
---

## 概念

- UMAP 把高維資料「投影」到 2D 或 3D，同時盡量保持原本的鄰近關係與整體拓撲結構。
- 與 [[t-SNE]] 相似，但通常速度更快、可擴展性更好，並保留較多全域結構。
- 比喻：高維資料像一張皺褶的布，UMAP 把布鋪平到桌面，盡量不拉斷鄰近的線。

## 核心流程

1. **流形假設（Manifold Assumption）**
   - 假設高維資料其實落在低維流形上（曲面或多維「膜」），目標是保留這個流形的幾何結構。
   - 參考：[[Manifold_Hypothesis]]
2. **建立鄰近圖（Graph Construction）**
   - 每個點找出 k 個最近鄰（k-NN）。
   - 計算鄰居間的連接強度（類似機率），形成反映局部結構的加權圖。
3. **拓撲建模（Fuzzy Simplicial Set）**
   - 把鄰近關係轉成「模糊集合」或機率式連接，讓局部結構的保留有彈性。
4. **低維嵌入（Low-Dimensional Embedding）**
   - 用類似 gradient descent 的方法優化低維排列。
   - 目標：讓低維的模糊圖與高維的一致，最小化 **cross-entropy loss**。

## 主要參數

| 參數 | 作用 |
| --- | --- |
| `n_neighbors` | 控制局部與全域的偏好；越大，保留的全域結構越多 |
| `min_dist` | 低維點之間的最小距離；越小，越能看到密集的群 |
| `n_components` | 目標維度，預設為 2 |
| `metric` | 距離度量，預設為 `euclidean`，也可用 `cosine`（適合 embedding） |

## UMAP 的優勢

- 計算速度快，適合大資料集（百萬級資料點可行）。
- 同時保留局部與部分全域結構。
- 參數直覺、可調性高。
- 支援監督式（Supervised UMAP）與半監督降維。

## 實作範例（Python）

```python
import umap
import numpy as np

# 假設 embeddings 是 (N, 512) 的 numpy array
reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric='cosine'   # 適合 L2-normalized embedding
)
embedding_2d = reducer.fit_transform(embeddings)
```

## 與 t-SNE 比較

| 項目 | t-SNE | UMAP |
| --- | --- | --- |
| 重點 | 局部結構（局部相似度） | 局部 + 部分全域（模糊拓撲圖） |
| 群體內 | 形狀清楚、細節漂亮 | 保持近鄰關係 |
| 群體間距離 | 可能任意變化，不可靠 | 通常較接近高維關係 |
| 速度 | 慢，大資料量更明顯 | 快，易處理大資料集 |
| 比喻 | 把皺褶布撕成小塊再各自鋪平：小塊細節清楚，整體相對位置失真 | 整張布慢慢鋪平：不撕裂，局部與整體都盡量保留 |

> [!warning] 補充：全域結構不要過度解讀
> UMAP 雖然比 t-SNE 保留更多全域資訊，但群與群之間的距離仍會受 `n_neighbors`、`min_dist` 與隨機初始化影響，不應直接當成真實距離。

## 相關筆記

- [[t-SNE]]
- [[Manifold_Hypothesis]]
- [[潛空間]]
- [[Dot_Product]]
