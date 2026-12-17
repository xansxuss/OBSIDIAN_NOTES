---
title: Stochastic Depth（stochastic_depth_prob）隨機深度機率
source:
author: Gao Huang 等人（原論文，2016）
published:
created: 2026-10-21
description: 訓練時隨機丟棄整個殘差區塊（drop path）的正規化技術，說明機率設定、數學式與 PyTorch 實作。
categorization: AI_system/training
tags:
  - 正規化
  - Regularization
  - StochasticDepth
  - drop-path
  - ResNet
  - ViT
  - PyTorch
---

## 概念

- 在訓練深層網路（ResNet、Vision Transformer）時，**隨機丟棄整個殘差區塊**；測試時使用完整網路。
- 與 Dropout 的差異：Dropout 丟的是單一神經元，Stochastic Depth 丟的是**整層／整個 block**。
- 在 `torchvision`、`timm` 中通常叫 `drop_path`，參數名稱為 `stochastic_depth_prob`。

## 數學表達

殘差區塊的輸出：

$$H_l = \text{ReLU}(b_l \cdot f_l(H_{l-1}) + H_{l-1})$$

$b_l$ 是伯努利隨機變數（Bernoulli）：

- **訓練階段**：$b_l$ 以存活機率 $p_l$ 為 1（保留該層），以 $1-p_l$ 為 0（跳過該層，只剩恆等映射）。**$1-p_l$ 就是 `stochastic_depth_prob`**（掉層機率）。
- **測試階段**：為了讓期望值一致，將分支依存活機率縮放：

$$H_l = \text{ReLU}(p_l \cdot f_l(H_{l-1}) + H_{l-1})$$

### 機率分佈策略：Linear Decay（線性遞減）

`stochastic_depth_prob` 通常不是全域固定值，而是隨層數線性增加：

| 位置 | 掉層機率 | 原因 |
| --- | --- | --- |
| 淺層 | 低（接近 0） | 淺層特徵對後續提取至關重要 |
| 深層 | 高（例如 0.5） | 深層冗餘性較高，丟棄有助於泛化 |

## 為什麼有效

1. **緩解梯度消失**：訓練時反向傳播路徑變短，梯度更容易傳回淺層。
2. **訓練加速**：跳過的 block 不用計算，實際計算量下降。
3. **強正規化**：避免模型過度依賴特定層，是 ViT 這類深層架構的常見設定。
4. **隱式集成**：等同於同時訓練多個不同深度的子網路組合。

## PyTorch 實作

邏輯分三步：(1) 評估模式或機率為 0 時直接回傳；(2) 以「每個樣本」為單位產生 0/1 mask；(3) 除以 `keep_prob` 補償期望值。

```python
import torch
import torch.nn as nn

class StochasticDepth(nn.Module):
    def __init__(self, prob: float):
        super().__init__()
        self.prob = prob  # 這是掉層的機率 (drop probability)

    def forward(self, x):
        # 評估模式或不丟層：直接回傳，不做任何處理
        if not self.training or self.prob == 0.0:
            return x

        keep_prob = 1 - self.prob
        # shape = (batch, 1, 1, ...)：每個樣本各自決定丟或不丟，其餘維度廣播
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # keep_prob + U[0,1) 後取 floor：以 keep_prob 的機率得到 1，否則為 0
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = random_tensor.floor()
        # 除以 keep_prob 以維持期望值；被丟的樣本整條分支輸出為 0
        return x.div(keep_prob) * binary_mask
```

使用方式（放在殘差分支輸出、加回主幹之前）：

```python
# x 為主幹；self.block 為殘差分支 f_l
x = x + self.drop_path(self.block(x))
```

> [!note] 補充：縮放位置的差異
> 原論文是在**測試時**乘上 $p_l$；上面的實作（`torchvision` / `timm` 慣例）改為在**訓練時**除以 `keep_prob`，因此測試時不需要再縮放，兩者期望值等價。

## 參數建議

- 小型模型：`stochastic_depth_prob` 約 **0.1**。
- 大型 ViT（ViT-L / ViT-H）：約 **0.4～0.5**。

## 相關筆記

- 架構：[[Transformer]]、[[CNN_reference]]
- 框架：[[Pytorch]]、[[torchvision]]
