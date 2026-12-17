---
title: AI 演算法導覽
source:
author:
published:
created: 2026-12-15
description: AI_system/Algorithm 的章節導覽：收錄模型與深度學習相關的演算法、損失函數與其數學基礎
categorization: AI_system/Algorithm
tags:
  - 導覽
  - 演算法
  - 深度學習
---

## 這個資料夾解決什麼問題

收錄**模型與深度學習相關的演算法**：降維與視覺化、目標偵測的損失函數，以及支撐這些演算法的線性代數基礎。

通用資料結構、排序與基礎演算法不放在這裡，改放 `foundation/algorithm/`。

## 子目錄與核心筆記

- **降維與視覺化**（本層）：[[UMAP]]、[[t-SNE]]。兩者都把高維資料投影到 2D 或 3D，UMAP 通常速度較快並保留較多全域結構。
- **Loss_function/**：[[Distribution_Focal_Loss]]。以離散機率分布取代單點預測，用於目標偵測的邊界框回歸。
- **math/**：[[Dot_Product]]。Cosine Similarity 與 Attention 所依賴的基礎向量運算。

## 閱讀順序建議

1. 先讀 [[Dot_Product]]，建立向量與相似度的基礎。
2. 再讀 [[t-SNE]] 與 [[UMAP]]，理解降維如何保留鄰近關係，並比較兩者的差異。
3. 最後讀 [[Distribution_Focal_Loss]]，它屬於偵測任務，與前兩者的應用場景不同。

## 尚未建立的連結

- [[Distribution_Focal_Loss]] 內引用的 `YOLOV8`、`IoU_Loss` 目前在 vault 中沒有對應檔案，待補。

## 檔案清單（自動列出）

```dataview
TABLE WITHOUT ID file.link AS 筆記, description AS 說明
FROM "AI_system/Algorithm"
WHERE file.name != "_index"
SORT file.name ASC
```
