---
title: LibTorch（C++ PyTorch）
source: https://github.com/clearhanhui/LearnLibTorch
author:
published:
created: 2026-07-28
description: LibTorch 是 PyTorch 的 C++ 前端，用於在 C++ 環境中載入與推論 PyTorch 模型。
categorization: AI_system/deployment
tags:
  - LibTorch
  - PyTorch
  - CPP
  - 推論
  - 部署
---

## 學習資源

- [LearnLibTorch（GitHub）](https://github.com/clearhanhui/LearnLibTorch) — 系統性的 LibTorch 學習範例，涵蓋模型載入、張量操作到推論流程

## 使用情境

LibTorch 適合以下場景：
- 在無 Python 環境的系統（嵌入式、工業設備）部署 PyTorch 模型
- 高效能推論服務（搭配 C++ 後端避免 Python GIL 限制）
- 與 TorchScript 搭配：先在 Python 端 `torch.jit.script()` 導出模型，再用 LibTorch 載入

## 基本使用流程

```cpp
#include <torch/script.h>  // LibTorch 核心頭文件

// 1. 載入 TorchScript 模型
torch::jit::script::Module module;
module = torch::jit::load("model.pt");

// 2. 準備輸入 Tensor
std::vector<torch::jit::IValue> inputs;
inputs.push_back(torch::ones({1, 3, 224, 224}));

// 3. 推論
auto output = module.forward(inputs).toTensor();
std::cout << output.sizes() << std::endl;
```

## 相關筆記

- [[deployment/pytorch/Pytorch|PyTorch 學習資源]]
- [[deployment/ONNX/_index|ONNX 部署]]
