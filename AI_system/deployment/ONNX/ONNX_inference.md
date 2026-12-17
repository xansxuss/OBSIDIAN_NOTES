---
title: ONNX 推論注意事項
source: https://onnx.ai/onnx/intro/python.html
author:
published:
created: 2026-07-28
description: 使用 ONNX Runtime 進行推論時的輸入格式要求與常見注意事項。
categorization: AI_system/deployment
aliases:
  - "ONNX inference"
tags:
  - ONNX
  - 推論
  - float32
  - 前處理
---

## 關鍵注意事項

OpenCV 讀入影像矩陣為 `int` array（`uint8`），而 ONNX 模型輸入通常為 `float32`。

**推論前必須先轉型：**

```python
import numpy as np
# 轉成 float32 再傳入 ONNX
input_tensor = image.astype(np.float32)
```

## 參考資源

1. [onnxruntime Python 推論範例](https://www.jb51.net/article/261136.htm)
2. [ONNX 官方 Python 介紹](https://onnx.ai/onnx/intro/python.html)

## 相關筆記

- [[deployment/ONNX/onnx_runtime_reference|ONNX Runtime 參考]]
- [[deployment/ONNX/onnx2tf_option|onnx2tf 參數說明]]
