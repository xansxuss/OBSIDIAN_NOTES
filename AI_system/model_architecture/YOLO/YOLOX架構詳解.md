---
title: YOLOX 架構與各部件數學推導
source: 
author: 
published: 
created: 2026-09-08
description: YOLOX 各部件（backbone、neck、decoupled head、anchor-free、SimOTA）的架構與數學原理整理
categorization: AI_system/model_architecture/YOLO
tags:
  - YOLOX
  - object-detection
  - anchor-free
  - deep-learning
  - computer-vision
  - SimOTA
  - PAFPN
---

## 概述

YOLOX（Megvii, 2021）是 YOLO 系列的重要轉折點，核心變革是把 anchor-based 設計換成 anchor-free，並解決分類與回歸任務共用同一組卷積導致互相干擾的問題。

```
輸入影像 → CSPDarknet backbone → PAFPN neck → Decoupled head ×3 尺度 → 輸出預測（SimOTA 標籤分配）
```

---

## Backbone：CSPDarknet

與 YOLOv5 相同，使用 CSP（Cross Stage Partial）結構。輸出三個尺度特徵圖（stride 8/16/32），對應小/中/大物件。

給定輸入 $X \in \mathbb{R}^{C \times H \times W}$：

$$X_1 = \text{Conv}_{1\times1}(X), \quad X_2 = \text{Conv}_{1\times1}(X)$$

$$X_1' = \text{Bottleneck}^{(n)}(X_1)$$

$$Y = \text{Conv}_{1\times1}\big(\text{Concat}(X_1', X_2)\big)$$

其中 Bottleneck：$X^{(k+1)} = X^{(k)} + \text{Conv}_{3\times3}\big(\sigma(\text{BN}(\text{Conv}_{1\times1}(X^{(k)})))\big)$

$\sigma$：SiLU 激活函數 $\sigma(x) = x \cdot \text{sigmoid}(x)$

640×640 輸入，三尺度輸出：
- $C_3$：stride 8，80×80
- $C_4$：stride 16，40×40
- $C_5$：stride 32，20×20

---

## Neck：PAFPN

雙向特徵融合（先 Top-down，再 Bottom-up）：

### Top-down（語意由深往淺傳）

$$P_5 = \text{Conv}_{1\times1}(C_5)$$

$$P_4 = \text{CSPLayer}\big(\text{Concat}(\text{Upsample}(P_5), C_4)\big)$$

$$P_3 = \text{CSPLayer}\big(\text{Concat}(\text{Upsample}(P_4), C_3)\big)$$

### Bottom-up（PAFPN 的 "PA" 部分，YOLOv3 只有 Top-down）

$$N_3 = P_3$$

$$N_4 = \text{CSPLayer}\big(\text{Concat}(\text{Downsample}(N_3), P_4)\big)$$

$$N_5 = \text{CSPLayer}\big(\text{Concat}(\text{Downsample}(N_4), P_5)\big)$$

> **對小物件友善**：淺層高解析度特徵不被單向丟棄，雙向融合讓每個尺度同時具備語意強度與空間解析度

---

## Head：Decoupled Head

每個尺度 $F \in \mathbb{R}^{256 \times H \times W}$，拆成兩條獨立卷積分支：

$$F_{\text{cls}} = \text{Conv}_{3\times3}(\text{Conv}_{3\times3}(F)), \quad F_{\text{reg}} = \text{Conv}_{3\times3}(\text{Conv}_{3\times3}(F))$$

三組輸出：

$$\hat{p}_{\text{cls}} = \text{sigmoid}(\text{Conv}_{1\times1}(F_{\text{cls}})) \in \mathbb{R}^{H \times W \times K}$$

$$\hat{p}_{\text{obj}} = \text{sigmoid}(\text{Conv}_{1\times1}(F_{\text{reg}})) \in \mathbb{R}^{H \times W \times 1}$$

$$(t_x, t_y, t_w, t_h) = \text{Conv}_{1\times1}(F_{\text{reg}}) \in \mathbb{R}^{H \times W \times 4}$$

### Loss

$$\mathcal{L} = \frac{\mathcal{L}_{\text{cls}} + \lambda \mathcal{L}_{\text{reg}}}{N_{\text{pos}}} + \frac{\mathcal{L}_{\text{obj}}}{N_{\text{total}}}$$

- $\mathcal{L}_{\text{cls}}$、$\mathcal{L}_{\text{obj}}$：BCE loss
- $\mathcal{L}_{\text{reg}}$：IoU loss（僅正樣本）
- $\lambda = 5$

---

## Anchor-free 解碼

不再預先定義 anchor box，每個 grid cell 只預測一組 bbox：

$$b_x = (t_x + i) \times s, \quad b_y = (t_y + j) \times s$$

$$b_w = e^{t_w} \times s, \quad b_h = e^{t_h} \times s$$

**優點**：
- 不受 anchor 形狀限制，小物件不漏檢
- 預測數量降至約 1/3，收斂加快

---

## SimOTA 標籤分配

把標籤分配轉為最佳運輸（Optimal Transport）問題，動態決定每個 GT 分配幾個正樣本。

### 配對成本

$$c_{ij} = \mathcal{L}_{\text{cls}}(\hat{p}_i, g_j) + \lambda_c \mathcal{L}_{\text{reg}}(\hat{b}_i, g_j)$$

### 動態 k 值估計

$$k_j = \text{round}\left(\sum_{i=1}^{q} \text{IoU}(\hat{b}_i, g_j)\right)$$

> 物件大 → $k_j$ 自動增大；小物件因 IoU 偏低 → $k_j$ 自動縮小

**「Sim」** = 用動態 top-k 取代精確 OT 求解（犧牲一點最優性換訓練速度）

---

## 對小物件偵測的意義

| 機制 | 作用 |
|---|---|
| PAFPN 雙向融合 | 淺層高解析度特徵不被丟棄 |
| Anchor-free | 不受預定義 anchor 尺寸限制 |
| SimOTA 動態 k | 小物件不被固定 IoU 門檻排除 |

## 相關筆記

- [[YOLO/two_decoupled_heads|Decoupled Head 設計原理]]
- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8（繼承 YOLOX 設計）]]
- [[深度學習特徵融合|特徵融合（FPN/BiFPN/PANet）]]
