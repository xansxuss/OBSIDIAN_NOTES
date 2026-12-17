---
title: Diffusion Models 擴散模型參考資源
source: https://learnopencv.com/denoising-diffusion-probabilistic-models/
author: 
published: 
created: 2026-11-05
description: 擴散模型（DDPM）的核心論文與教學資源整理，含理論與實作指引。
categorization: AI_system/multimodal/generate_image_model
tags:
  - Diffusion-Model
  - DDPM
  - 生成模型
  - 影像生成
  - 深度學習
---

## 核心概念

**Diffusion Model（擴散模型）** 是透過學習「逐步加噪 → 逐步去噪」過程，讓模型能從純噪聲重建出有意義圖像的生成模型。

### 前向過程（加噪）

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}\, x_{t-1},\, \beta_t I)$$

從原始圖像 $x_0$ 一步步加入 Gaussian noise，最終 $x_T \sim \mathcal{N}(0, I)$。

### 反向過程（去噪）

$$p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1};\, \mu_\theta(x_t, t),\, \Sigma_\theta(x_t, t))$$

模型（通常是 U-Net）預測每一步的去噪方向，從噪聲還原出圖像。

### 訓練目標

$$\mathcal{L} = \mathbb{E}_{x_0, \epsilon, t}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

預測每步加入的 noise $\epsilon$，而非直接預測 $x_0$（DDPM 的關鍵設計）。

---

## 主要變體比較

| 模型 | 特色 | 推論速度 |
|---|---|---|
| DDPM（Ho et al., 2020） | 原始論文，1000步 | 慢 |
| DDIM | 確定性取樣，可跳步 | 快 10～50× |
| Stable Diffusion | Latent Space 中運算（LDM） | 快，記憶體需求低 |
| Score-based SDE | 連續時間統一框架 | 彈性 |

---

## 參考資源

| 標題 | 連結 |
|---|---|
| 66個擴散模型Diffusion Models經典論文 | [Medium](https://tomohiroliu22.medium.com/66%E5%80%8B%E6%93%B4%E6%95%A3%E6%A8%A1%E5%9E%8Bdiffusion-models%E7%B6%93%E5%85%B8%E8%AB%96%E6%96%87-31ebe39e697f) |
| An In-Depth Guide to DDPM – From Theory to Implementation | [LearnOpenCV](https://learnopencv.com/denoising-diffusion-probabilistic-models/) |

---

## 相關筆記

- [[generate_image_model/diffusion_model/Dreambooth|Dreambooth 個性化微調]]
- [[generate_image_model/LoRA/LoRA_Reference_web|LoRA 微調資源]]
- [[model_architecture/REID/Mutual_Mean-Teaching|MMT（score-based 相關）]]
