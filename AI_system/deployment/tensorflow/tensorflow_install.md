---
title: TensorFlow 安裝與 GPU 驗證
source:
author:
published:
created: 2026-07-28
description: pip 安裝 TensorFlow 2.6.0 並驗證 GPU 裝置可用性的指令。
categorization: AI_system/deployment
aliases:
  - "tensorflow install"
tags:
  - TensorFlow
  - 安裝
  - GPU
  - CUDA
---

## 安裝指令

```bash
pip install tensorflow==2.6.0
```

## 驗證 GPU 可用性

```python
import tensorflow as tf

print(tf.test.is_gpu_available())

gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
cpus = tf.config.experimental.list_physical_devices(device_type='CPU')
print(gpus, '\n', cpus)
```

```bash
# 命令列快速驗證
python3 -c "import tensorflow as tf; print(tf.test.is_gpu_available())"
python3 -c "import tensorflow as tf; gpus = tf.config.experimental.list_physical_devices(device_type='GPU'); print(gpus, '\n')"
```

> **注意**：`tf.test.is_gpu_available()` 在 TF 2.x 已標記為 deprecated，建議改用 `tf.config.list_physical_devices('GPU')`。

## 相關筆記

- [[deployment/tensorflow/Tensorflow|TensorFlow 學習資源]]
