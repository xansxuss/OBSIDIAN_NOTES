---
title: Transformer 架構實作參考
source: https://zhuanlan.zhihu.com/p/339207092
author:
published:
created: 2026-07-28
description: Transformer 架構的 PyTorch 實作教學連結，包含從零手寫 Self-Attention 與完整模型。
categorization: AI_system/model_architecture
tags:
  - Transformer
  - Self-Attention
  - PyTorch
  - NLP
  - 實作
---

## 學習資源

| 資源 | 說明 |
|---|---|
| [搞懂 Transformer 結構，看這篇 PyTorch 實作就夠了](https://zhuanlan.zhihu.com/p/339207092) | 完整 Transformer PyTorch 實作，結構清晰，附圖說明 |
| [從零實作 Transformer 模型](https://zhuanlan.zhihu.com/p/420474770) | 一步步手寫，講解每個元件的原理與程式碼 |

## Transformer 核心元件

```
Input Embedding + Positional Encoding
         ↓
  Multi-Head Self-Attention
         ↓
  Add & Norm (Residual)
         ↓
  Feed-Forward Network (FFN)
         ↓
  Add & Norm (Residual)
  ×N Encoder Blocks
```

- **Self-Attention**：`Q·K^T / √d_k` → Softmax → `×V`，捕捉序列內任意位置的關係
- **Multi-Head**：多組 Attention 並行，各自學習不同的子空間特徵
- **Positional Encoding**：以 sin/cos 函數為序列位置編碼，補足無序列概念的 Attention

## 相關筆記

- [[multimodal/generate_language_model/_index|LLM]]
- [[Algorithm/math/Dot_Product|Dot Product（Scaled Dot-Product Attention）]]
