---
title: MMT - Mutual Mean Teaching for Unsupervised Domain Adaptation ReID
source: https://arxiv.org/abs/2001.01526
author: Yixiao Ge et al.
published: 2020-01-06
created: 2026-07-28
description: MMT 以雙 EMA 教師互相產生 pseudo label、交叉校正，解決無標注目標域的 ReID 跨域遷移問題。
categorization: AI_system/model_architecture/REID
tags:
  - ReID
  - 人物再辨識
  - UDA
  - 無監督域適應
  - Pseudo-Label
  - EMA
  - 度量學習
---

## 核心想法

MMT（Mutual Mean Teaching）讓兩個模型互相當彼此的「穩定老師」，透過 EMA 方式產生更乾淨的 pseudo labels，再把 noise refine 掉，讓模型在沒有 target domain 標籤的情況下站穩腳步。

> **一句話：兩個學生互相看對方的筆記，再拿對方的筆記當成「比較不會爆炸的」標籤，來修正自己。**

---

## 為什麼需要 MMT？

ReID 在不同攝影機、光線、背景、遮擋下都會造成 **domain shift**：
- Source domain 預訓練再好，到 target domain 沒標籤就翻車
- Pseudo labeling 是主流做法，但 pseudo labels 常帶噪音（尤其多攝影機場景）

MMT 是來**除毒**的。

---

## Pipeline 架構

```
Source Domain 預訓練
        ↓
兩個 Backbone A、B（架構相同，初始化不同）
        ↓
各自維護 EMA Teacher
   A → A_teacher（smooth, Zen）
   B → B_teacher（smooth, Zen）
        ↓
Cross Pseudo Label 生成
   A 的 pseudo label ← B_teacher 產生
   B 的 pseudo label ← A_teacher 產生
        ↓
Clustering（DBSCAN / k-means）→ ID 分組
        ↓
Mutual Label Refinery
   兩組 pseudo labels 互相校正（agree → 可信，disagree → 去噪）
        ↓
訓練目標域 ReID 模型
```

---

## 設計細節

### 雙 EMA 教師

| 元件 | 說明 |
|---|---|
| Student A / B | 兩個架構相同、初始化不同的 backbone |
| A_teacher | A 的 EMA（exponential moving average），滑動平均 |
| B_teacher | B 的 EMA |

初始化不同 → 兩者對未知 domain 的錯誤不完全同步 → 分散風險

**EMA 更新**：$\theta_{\text{teacher}} \leftarrow \alpha \theta_{\text{teacher}} + (1-\alpha) \theta_{\text{student}}$

### Cross Pseudo Label 生成

- **A 的標籤**：由 B_teacher 生成（對方老師的穩定視角）
- **B 的標籤**：由 A_teacher 生成

互相產生 pseudo label 再互相訓練 = 「交叉減速的小型對稱協議」

### Clustering

使用 DBSCAN 或 k-means 把 target domain 特徵分群：
- 群 ID 作為 pseudo identity label
- DBSCAN 不需預先指定群數，更適合 ReID 未知身份數量的場景

---

## Loss 設計

| Loss | 作用 |
|---|---|
| **Soft-label Cross Entropy** | Teacher logits 產生 soft targets，比 hard label 更穩定 |
| **Triplet Loss** | 強化 metric learning（anchor-positive 比 anchor-negative 更近） |
| **Consistency Regularization** | 讓 student 輸出不要與 teacher 差太遠 |

組合讓 pseudo labels 比純 hard cluster 更穩定、更「連續」。

---

## 效能比較（跨域 ReID 標準 Benchmark）

| 方法 | Market→Duke mAP | Duke→Market mAP |
|---|---|---|
| Baseline（直接遷移） | ~27% | ~38% |
| MMT（ICLR 2020） | ~65% | ~71% |

在 Market1501、DukeMTMC-ReID、MSMT17 跨域場景均優於單 teacher 或 hard pseudo label 方法。

---

## 哲學角度

| 抽象概念 | MMT 對應 |
|---|---|
| 穩定教師（EMA） | 緩慢的統計真相 |
| 不穩定學生 | 模型每次 forward 的躁動 |
| 雙向校正 | 多視角建構一致世界觀 |

與現代大型模型的 self-distillation 越來越像 — UDA ReID 是自我一致性學習（self-consistency learning）最典型的版本之一。

## 相關筆記

- [[dataset_engine/Manifold_Hypothesis|流形假說（特徵空間理論基礎）]]
- [[dataset_engine/潛空間|潛空間（Latent Space）]]
- [[YOLO/YOLOX架構詳解|YOLOX（metric learning 在偵測中的應用）]]
