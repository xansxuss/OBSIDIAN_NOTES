---
title: PyTorch nn.BCEWithLogitsLoss
source:
author:
published:
created: 2026-07-28
description: BCEWithLogitsLoss 整合 Sigmoid 與 BCE 損失，數值穩定且支援 pos_weight 處理類別不平衡問題。
categorization: AI_system/deployment
tags:
  - PyTorch
  - 損失函數
  - 二元分類
  - BCEWithLogitsLoss
  - 類別不平衡
---

## 核心原理

`BCEWithLogitsLoss` 將 `Sigmoid` 層與 `BCELoss`（Binary Cross Entropy）整合，直接接受模型的原始輸出（Logits）。

$$L = -[y \cdot \log(\sigma(x)) + (1 - y) \cdot \log(1 - \sigma(x))]$$

其中 $\sigma(x) = \dfrac{1}{1 + e^{-x}}$ 為 Sigmoid 函數。

---

## 為何不分開用 Sigmoid + BCELoss？

1. **數值穩定性**：Logits 值極大或極小時，先做 Sigmoid 再取 Log 容易溢位。`BCEWithLogitsLoss` 利用 **Log-Sum-Exp 技巧**避免此問題。
2. **效能**：合併為單一算子，減少中間張量產生，速度稍快。

---

## 關鍵參數：`pos_weight`

處理**類別不平衡（Class Imbalance）**的利器：

```python
# 正樣本的損失權重放大 5 倍
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]))
```

---

## 程式碼範例

```python
import torch
import torch.nn as nn

# 假設 Batch Size = 3
input_logits = torch.randn(3, requires_grad=True)
target = torch.empty(3).random_(2)  # 二元標籤：0 或 1

criterion = nn.BCEWithLogitsLoss()
loss = criterion(input_logits, target)
loss.backward()

print(f"Logits: {input_logits}")
print(f"Loss: {loss.item()}")
```

---

## 比較表

| **特性** | **BCELoss** | **BCEWithLogitsLoss** |
|---|---|---|
| 輸入內容 | 機率值 (0~1) | 原始 Logits (-∞ ~ +∞) |
| 內建激活 | 無 | 內建 Sigmoid |
| 穩定性 | 較差（易梯度消失或溢位） | **優（推薦使用）** |
| 類別權重 | 僅支援 `weight` | 支援 `weight` 與 `pos_weight` |

## 相關筆記

- [[deployment/pytorch/function/nn_CrossEntropyLoss|nn.CrossEntropyLoss]]
