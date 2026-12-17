---
title: PyTorch 1.12.0 + CUDA 11.6 安裝指令
source: https://hub.docker.com/r/pytorch/pytorch/tags
author:
published:
created: 2026-07-28
description: pip 安裝 PyTorch 1.12.0（CUDA 11.6）並驗證 GPU 可用性，附 Docker image 資源。
categorization: AI_system/deployment
aliases:
  - "pytorch 12.0 install"
tags:
  - PyTorch
  - CUDA
  - 安裝
  - Docker
---

## pip 安裝指令

```bash
pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 torchaudio==0.12.0 \
    --extra-index-url https://download.pytorch.org/whl/cu116
```

## 驗證 GPU 可用性

```python
import torch
print(torch.cuda.is_available())
```

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

## PyTorch Docker Image

- [pytorch/pytorch Docker Hub](https://hub.docker.com/r/pytorch/pytorch/tags?page=1)

## 相關筆記

- [[deployment/pytorch/Build_PyTorch_from_Source_with_CUDA_12.2.1_with_Ubuntu_22.04|從原始碼編譯 PyTorch]]
- [[deployment/pytorch/Pytorch|PyTorch 學習資源]]
