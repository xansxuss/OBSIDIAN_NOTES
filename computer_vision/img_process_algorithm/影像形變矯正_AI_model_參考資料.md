---
title: 影像形變矯正 AI Model 參考資料
source: 
author: 
published: 
created: 2026-11-05
description: 擴散模型與生成式 AI 用於影像修復、去噪、人臉還原的論文整理（Palette / RePaint / DDRM / CodeFormer / GFP-GAN）
categorization: computer_vision/img_process_algorithm
aliases:
  - "影像形變矯正_AI_model_參考資料"
tags:
  - diffusion-model
  - image-restoration
  - inpainting
  - face-restoration
  - GAN
  - DDPM
  - CodeFormer
  - GFP-GAN
  - Palette
  - RePaint
---

## 論文清單

### 1. Palette — Image-to-Image Diffusion Models

- **論文**：[arxiv 2111.05826](https://arxiv.org/pdf/2111.05826.pdf)
- **一句話摘要**：統一擴散模型框架，一個模型同時搞定上色、修補、去裁剪、JPEG 修復四大任務，全面超越 GAN/回歸基線，且無需任務特定超參數。
- **亮點**：
  - L2 vs L1 在去雜訊目標中的多樣性差異分析
  - 自注意力（Self-Attention）在神經架構中的重要性驗證
  - 提倡 ImageNet 統一評估協議（FID + IS + ResNet-50 分類準確度 + 感知距離）

---

### 2. RePaint — Inpainting using Denoising Diffusion Probabilistic Models

- **論文**：[arxiv 2201.09865](https://arxiv.org/pdf/2201.09865.pdf)
- **一句話摘要**：利用預訓練 DDPM 做自由形式修補，僅操作採樣過程而不修改網路本身，對任意遮罩形狀泛化能力優秀。
- **亮點**：
  - 不需要針對特定遮罩分佈重新訓練
  - 未遮罩區域利用原始圖像資訊作為反向擴散迭代的條件
  - 在 6 種遮罩分佈中的 5 種超越自回歸方法和 GAN

---

### 3. DDRM — Denoising Diffusion Restoration Models

- **論文**：[arxiv 2201.11793](https://arxiv.org/pdf/2201.11793.pdf)
- **一句話摘要**：利用預訓練擴散生成模型解決線性反問題（超解析度、去模糊、修補、上色），比競爭對手快 5 倍，泛化能力強。
- **適用任務**：超解析度 / 去模糊 / 圖像修補 / 上色
- **亮點**：
  - 無需針對每項修復任務重新訓練
  - 在 ImageNet 上推論速度是其他無監督方法的 5 倍以上

---

### 4. CodeFormer — Towards Robust Blind Face Restoration with Codebook Lookup Transformer

- **論文**：[arxiv 2206.11253](https://arxiv.org/pdf/2206.11253.pdf)
- **一句話摘要**：學習離散 Codebook 先驗 + Transformer 全域建模，在嚴重退化輸入下仍能生成逼真人臉，支援品質/保真度可控的 Trade-off。
- **核心機制**：
  - **Codebook Prior**：在小型代理空間中學習離散先驗，大幅降低映射不確定性
  - **Transformer 預測**：GlobalContext 建模 → 預測最接近目標的 Code
  - **可控特徵轉換（CFTM）**：用一個旋鈕在還原品質和原圖保真度之間自由切換

---

### 5. GFP-GAN — Towards Real-World Blind Face Restoration with Generative Facial Prior

- **論文**：[arxiv 2101.04061](https://arxiv.org/pdf/2101.04061.pdf)
- **一句話摘要**：借用預訓練人臉 GAN 豐富的生成先驗（GFP），透過空間特徵變換層（SFT）注入修復流程，單次前向傳遞同時還原細節與色彩。
- **核心機制**：
  - **Generative Facial Prior（GFP）**：來自預訓練 StyleGAN 的豐富人臉統計資訊
  - **SFT Layer**：將 GFP 以空間對齊的方式注入，保真度與逼真度兼顧
  - 比 GAN inversion 方法快，無需 image-specific 推論時最佳化

---

## 比較表

| 論文 | 方法類型 | 適用任務 | 特色 |
|---|---|---|---|
| Palette | 擴散模型 | 通用影像轉換 | 統一框架，4 任務一模型 |
| RePaint | DDPM 修補 | 自由形式修補 | 任意遮罩泛化 |
| DDRM | 擴散 + 線性反問題 | SR/去模糊/修補/上色 | 快 5×，泛化強 |
| CodeFormer | Codebook + Transformer | 人臉還原 | 可控保真/品質 Trade-off |
| GFP-GAN | GAN 先驗 + SFT | 人臉還原 | 單次前向推論 |

## 延伸閱讀

- [[小物件偵測技術方法與論文整理]] — 其他影像增強在偵測中的應用
- [[warpAffine]] — 幾何修正基礎
