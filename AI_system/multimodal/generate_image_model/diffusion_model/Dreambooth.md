---
title: DreamBooth 個性化影像生成微調
source: https://ithelp.ithome.com.tw/articles/10333641
author: 
published: 
created: 2026-11-05
description: DreamBooth 透過少量圖片微調 Diffusion Model，讓模型學會特定主體的外觀並在新場景中生成。
categorization: AI_system/multimodal/generate_image_model
tags:
  - DreamBooth
  - Diffusion-Model
  - 個性化生成
  - fine-tuning
  - Stable-Diffusion
---

## 核心概念

**DreamBooth**（Google, 2022）讓你只需 3～10 張特定主體（人臉、物品、寵物等）的照片，就能讓預訓練 Diffusion Model 學會該主體的外觀，並以文字提示在新場景中生成。

---

## 訓練原理

### Rare Token 技巧

使用一個罕見的詞（如 `sks`）綁定主體：

```
"A photo of a sks dog"
```

讓模型不會把概念混入 `dog` 的一般語義，只與特定主體對應。

### Prior Preservation Loss

為了防止**過擬合**與 **language drift**（`dog` 的一般意義被洗掉），同時保留 class prior：

$$\mathcal{L} = \mathcal{L}_{\text{subject}} + \lambda \cdot \mathcal{L}_{\text{prior}}$$

- $\mathcal{L}_{\text{subject}}$：用你的 3～10 張照片微調
- $\mathcal{L}_{\text{prior}}$：用模型自行生成的同類別圖像保持原有理解

---

## 訓練資料要求

| 項目 | 建議 |
|---|---|
| 圖片數量 | 3～10 張 |
| 圖片解析度 | 512×512 或 768×768 |
| 多樣性 | 不同角度、光線、背景，避免完全相似 |
| 主體清晰度 | 主體明顯，背景乾淨較佳 |

---

## DreamBooth vs LoRA 比較

| 面向 | DreamBooth | LoRA |
|---|---|---|
| 微調範圍 | 全模型（UNet + Text Encoder） | 低秩矩陣（部分層） |
| 儲存大小 | 完整模型（~2GB+） | Adapter 檔（~100MB） |
| 訓練時間 | 較長 | 較短 |
| 合適場景 | 單一主體個性化 | 風格/概念注入 |

> **現代做法**：DreamBooth + LoRA 結合（DreamBooth-LoRA），只微調低秩矩陣，更省記憶體與儲存空間。

---

## 參考資源

- [Dreambooth，夢幻般的驚嘆調（iThome）](https://ithelp.ithome.com.tw/articles/10333641)
- Google 原始論文：[DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242)

---

## 相關筆記

- [[generate_image_model/diffusion_model/diffusion|Diffusion Model 核心原理]]
- [[generate_image_model/LoRA/LoRA_Reference_web|LoRA 資源]]
- [[generate_language_model/LLM_LoRA微調_程式專用模型與NIM部署|LLM LoRA 微調（文字模型版本）]]
