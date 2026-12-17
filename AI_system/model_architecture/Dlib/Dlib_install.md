---
title: Dlib 安裝教學
source: https://medium.com/@haris.ops/how-to-build-dlib-library-with-c-interface-57bc91cd7855
author:
published:
created: 2026-07-28
description: Dlib 函式庫在各平台的安裝方式，含 C++ 介面、GPU 加速（Ubuntu）及共享函式庫編譯。
categorization: AI_system/model_architecture
aliases:
  - "Dlib install"
tags:
  - Dlib
  - 安裝
  - CPP
  - 人臉辨識
  - GPU
  - Ubuntu
---

## 安裝參考資源

| 資源 | 平台 | 說明 |
|---|---|---|
| [How to build Dlib library with C++ interface](https://medium.com/@haris.ops/how-to-build-dlib-library-with-c-interface-57bc91cd7855) | 通用 | C++ 介面編譯安裝 |
| [Installing Dlib GPU version on Ubuntu](https://medium.com/@shivajidulal98/installing-dlib-gpu-version-on-ubuntu-1b3d6476d665) | Ubuntu | CUDA GPU 加速版安裝 |
| [Dlib 編譯為 Shared Library](https://medium.com/@ngocphamm/compile-dlib-as-shared-library-for-python-with-nvidia-gpu-support-cd63e8d31a06) | Ubuntu | 編譯為 .so 供 Python 使用 |

## 快速安裝（Python）

```bash
# 建議先安裝 cmake
pip install cmake
pip install dlib
```

## 從原始碼編譯（C++/GPU 加速）

```bash
# 1. 下載原始碼
git clone https://github.com/davisking/dlib.git
cd dlib

# 2. 建立 build 目錄
mkdir build && cd build

# 3. 設定編譯（啟用 CUDA）
cmake .. -DDLIB_USE_CUDA=1 -DUSE_AVX_INSTRUCTIONS=1

# 4. 編譯
cmake --build . --config Release

# 5. 安裝（選用）
sudo make install
```

## 注意事項

- GPU 版本需要 CUDA 與 cuDNN 已正確安裝
- 人臉偵測需搭配 shape predictor 模型檔（`shape_predictor_68_face_landmarks.dat`）
- Python binding 在 `dlib/python` 下，可用 `python setup.py install` 安裝

## 相關筆記

- [[REID/Mutual_Mean-Teaching|REID 人物再辨識]]
- [[deployment/pytorch/Pytorch|PyTorch 部署]]
