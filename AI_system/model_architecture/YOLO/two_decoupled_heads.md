---
title: Decoupled Head 分離偵測頭設計
source: 
author: 
published: 
created: 2026-07-28
description: 物件偵測中 Decoupled Head（分類頭與回歸頭分離）的設計原理與 C++ LibTorch 實作範例。
categorization: AI_system/model_architecture/YOLO
tags:
  - Decoupled-Head
  - YOLO
  - 物件偵測
  - LibTorch
  - CPP
  - anchor-free
---

## 核心概念

**「two decoupled heads」**：一顆腦袋負責「看」（語意），另一顆負責「講」（幾何），互不干擾。

在物件偵測（YOLO 系列、anchor-free、DETR-ish）中：

> 把 **Classification Head（分類頭）** 和 **Regression Head（框座標頭）** 拆開，分離訓練、各自最佳化

### 為何要拆？

| 任務 | 需要的特徵類型 | 問題 |
|---|---|---|
| 分類（Classification） | **語意特徵**（這是什麼？） | 拆前：兩者共用卷積路徑 |
| 回歸（Regression） | **幾何特徵**（在哪裡？多大？） | 兩者梯度互相干擾、收斂慢 |

### 拆頭的好處
- 分類 head 更「語意腦」
- 回歸 head 更「幾何腦」
- 兩邊 gradient 不互相搞破壞
- 收斂更穩、box 品質更高

---

## 架構示意

```
backbone + neck
     ↓
  feature map
     ↙         ↘
分類分支          回歸分支
Conv → Conv      Conv → Conv
    ↓                ↓
 cls logits       bbox (x,y,w,h)
```

進階變體可各自設定：
- 不同卷積深度
- 不同 Loss 函數
- 不同 feature injection
- 不同 activation
- 不同 anchor 設定（甚至 anchor-free）

---

## 採用 Decoupled Head 的模型

| 模型 | 備注 |
|---|---|
| YOLOX | 首個 YOLO 採用 decoupled head + anchor-free |
| YOLOv8 | 繼承 YOLOX 設計 |
| YOLOv9 | 延伸改進 |
| RT-DETR | Transformer-based 偵測器 |
| FCOS | anchor-free 經典 |
| RetinaNet | 分類/回歸分頭設計 |

---

## C++ LibTorch 實作骨架

```cpp
#include <torch/torch.h>
#include <iostream>

// 最小 Decoupled Detector Head
struct DecoupledHeadImpl : torch::nn::Module {
    // 分類 head
    torch::nn::Sequential cls_head;
    // 邊界框回歸 head
    torch::nn::Sequential reg_head;

    DecoupledHeadImpl(int in_channels, int num_classes) {
        // 兩層卷積示範
        cls_head = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, 128, 3).padding(1)),
            torch::nn::ReLU(),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(128, num_classes, 1))
        );
        reg_head = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, 128, 3).padding(1)),
            torch::nn::ReLU(),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(128, 4, 1)) // 4: x,y,w,h
        );

        register_module("cls_head", cls_head);
        register_module("reg_head", reg_head);
    }

    // forward 接受共享 feature map
    std::pair<torch::Tensor, torch::Tensor> forward(torch::Tensor x) {
        auto cls_logits = cls_head->forward(x);
        auto reg_preds  = reg_head->forward(x);
        return {cls_logits, reg_preds};
    }
};
TORCH_MODULE(DecoupledHead);

int main() {
    // 模擬 backbone 輸出：batch=2, channels=256, H=32, W=32
    torch::Tensor feat = torch::rand({2, 256, 32, 32});

    DecoupledHead head(256, 20); // 20 classes

    auto [cls_out, reg_out] = head->forward(feat);
    // cls_out: [2, 20, 32, 32]
    // reg_out: [2,  4, 32, 32]

    std::cout << "Cls output: " << cls_out.sizes() << std::endl;
    std::cout << "Reg output: " << reg_out.sizes() << std::endl;
    return 0;
}
```

**重點說明：**
1. 分類和回歸 head 完全分開（各自有獨立卷積）
2. `forward` 輸出 `{cls_logits, reg_preds}` 一個 pair
3. 對應 YOLOv8 / FCOS / RetinaNet 的 decoupled head 思路

## 相關筆記

- [[YOLO/YOLOX架構詳解|YOLOX 架構詳解（含 Decoupled Head 數學推導）]]
- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8]]
- [[deployment/pytorch/libtorch/libtorch|LibTorch C++ 部署]]
