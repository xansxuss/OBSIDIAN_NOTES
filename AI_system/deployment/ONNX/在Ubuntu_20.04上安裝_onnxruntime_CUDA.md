---
title: Ubuntu 安裝 ONNX Runtime GPU 版本
source: https://blog.csdn.net/qq_42995327/article/details/121034487
author:
published:
created: 2026-07-28
description: 在 Ubuntu 20.04 與 Jetson 平台安裝支援 CUDA 的 ONNX Runtime，以及驗證 CUDA provider 是否可用的方法。
categorization: AI_system/deployment
aliases:
  - "在ubuntu 20.04 上 安装 onnxruntime CUDA"
tags:
  - onnxruntime
  - CUDA
  - Ubuntu
  - Jetson
  - 安裝
---

## 參考資源

| 平台 | 連結 |
|---|---|
| Ubuntu 20.04 安裝 onnxruntime CUDA | [CSDN](https://blog.csdn.net/qq_42995327/article/details/121034487) |
| Ubuntu onnxruntime C++ 安裝 | [51CTO](https://blog.51cto.com/u_15699099/5649211) |
| CUDA 12 環境下安裝 onnxruntime-gpu | [HackMD](https://hackmd.io/@iii-gai/Byjrqrb00) |

## 驗證 CUDA Provider 是否啟用

```python
import onnxruntime as ort

# 列出所有可用的 Execution Provider
print(ort.get_available_providers())
```

```python
import onnxruntime as ort

# 建立一個超小的虛擬 Session 測試
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
try:
    opts = ort.SessionOptions()
    sess = ort.InferenceSession(bytes(), opts, providers=providers)
except Exception as e:
    # 這裡通常會噴出真正的 libcudnn.so.x 找不到的錯誤
    print(f"深度錯誤資訊: {e}")

print(f"實際使用的 Provider: {ort.get_available_providers()}")
```

## Nvidia Jetson 安裝

```bash
pip3 install onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

## 相關筆記

- [[deployment/ONNX/onnx_runtime_reference|ONNX Runtime 參考資源]]
