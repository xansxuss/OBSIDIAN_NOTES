---
title: PyTorch nn.CrossEntropyLoss
source:
author:
published:
created: 2026-07-28
description: CrossEntropyLoss 整合 LogSoftmax 與 NLLLoss，是 PyTorch 多類別分類的標準損失函數，支援類別權重與 ignore_index。
categorization: AI_system/deployment
tags:
  - PyTorch
  - 損失函數
  - 分類
  - CrossEntropyLoss
  - Softmax
---

## 核心原理

`nn.CrossEntropyLoss` 是 `nn.LogSoftmax()` + `nn.NLLLoss()` 的封裝：

1. **Softmax**：將 Raw Logits 轉換為機率分佈
2. **Log**：對機率取對數
3. **NLLLoss**：計算預測與真實標籤的距離

$$loss(x, class) = -x[class] + \log\left(\sum_j \exp(x[j])\right)$$

---

## 輸入規範

| 資料 | Shape | 型別 | 說明 |
|---|---|---|---|
| Input (Logits) | `(N, C)` | `float32` | **不需要**先過 Softmax |
| Target（類別索引） | `(N,)` | `torch.long` | 值為 0 到 C-1 |
| Target（機率分佈，PyTorch 1.10+） | `(N, C)` | `float32` | 可用於 Label Smoothing |

語義分割輸入格式：`(N, C, d1, d2, ..., dk)`

---

## 重要參數

| **參數** | **說明** |
|---|---|
| `weight` | 1D Tensor，手動為每個類別指定損失權重，適合樣本不平衡 |
| `ignore_index` | 忽略該標籤的損失計算，常用於 Padding（如 NLP 中的 `<PAD>`）|
| `reduction` | `mean`（預設）、`sum` 或 `none`（回傳每個樣本的 Loss Tensor） |

---

## 程式碼範例

```python
import torch
import torch.nn as nn

# 假設有 3 個類別，Batch size 為 2
loss_fn = nn.CrossEntropyLoss()

# 模型輸出的 Raw Logits（未經過 Softmax）
input_logits = torch.randn(2, 3, requires_grad=True)

# 真實標籤（索引形式）
target = torch.tensor([1, 0], dtype=torch.long)

output = loss_fn(input_logits, target)
output.backward()

print(f"Logits:\n{input_logits}")
print(f"Loss: {output.item()}")
```

---

## ⚠️ 常見坑點

- **不要重複過 Softmax**：模型最後一層若已加 `nn.Softmax`，再丟進 `CrossEntropyLoss` 會導致數值不穩定且梯度計算錯誤。

## 相關筆記

- [[deployment/pytorch/function/nn_BCEWithLogitsLoss|nn.BCEWithLogitsLoss]]
- [[AI_system/Algorithm/Loss_function/Distribution_Focal_Loss|Distribution Focal Loss]]
