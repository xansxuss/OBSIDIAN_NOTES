---
title: LoRA 微調參考資源
source: https://vocus.cc/article/642db062fd897800014596ad
author: 
published: 
created: 2026-11-05
description: LoRA（Low-Rank Adaptation）的原理說明與影像生成微調的參考連結整理。
categorization: AI_system/multimodal/generate_image_model
tags:
  - LoRA
  - fine-tuning
  - Stable-Diffusion
  - 低秩適應
  - 生成模型
---

## LoRA 核心原理

**LoRA（Low-Rank Adaptation）** 在不改動原始模型權重的情況下，注入一對低秩矩陣來學習領域偏移：

$$W' = W + \Delta W = W + BA$$

- $W \in \mathbb{R}^{d \times k}$：原始凍結權重
- $B \in \mathbb{R}^{d \times r}$，$A \in \mathbb{R}^{r \times k}$：訓練的低秩矩陣
- $r \ll \min(d, k)$：秩，通常 4～64

訓練時只更新 $A$ 和 $B$，參數量大幅降低（約為全量微調的 0.1%～1%）。

---

## LoRA 在影像生成的應用

| 應用 | 說明 |
|---|---|
| 風格 LoRA | 學習特定畫風（水彩、漫畫、寫實等） |
| 角色 LoRA | 學習特定角色外觀 |
| 概念 LoRA | 注入新的概念（特定物品、場景） |
| DreamBooth-LoRA | 個人主體 + LoRA 低成本版本 |

---

## 影像生成 LoRA 訓練工具

| 工具 | 特色 |
|---|---|
| [kohya_ss](https://github.com/kohya-ss/sd-scripts) | 功能最完整，支援多種訓練方式 |
| [OneTrainer](https://github.com/Nerogar/OneTrainer) | GUI 介面，適合新手 |
| [EveryDream2trainer](https://github.com/victorchall/EveryDream2trainer) | 主打資料處理 pipeline |
| diffusers（Hugging Face） | Python API，整合度最高 |

---

## 參考資源

- [LoRA 微調說明文章（vocus.cc）](https://vocus.cc/article/642db062fd897800014596ad)

---

## 相關筆記

- [[generate_image_model/diffusion_model/Dreambooth|DreamBooth 個性化微調]]
- [[generate_image_model/diffusion_model/diffusion|Diffusion Model 核心原理]]
- [[generate_language_model/LLM_LoRA微調_程式專用模型與NIM部署|LLM LoRA 微調（文字模型）]]
