---
title: cuDNN 8.9.7 Developer Guide Ch01 - Overview
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Developer Guide 第 1 章：Overview
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/DeveloperGuide
tags:
  - cuDNN
  - developer-guide
  - nvidia
  - GPU
---

# 第 1 章 Overview

> 官方章節：1. Overview

- cuDNN 提供：卷積（含 cross-correlation）、矩陣乘法、pooling、softmax、各種 activation（relu、tanh、sigmoid、elu、gelu、softplus、swish）、pointwise 運算、tensor 轉換、LRN／LCN／BatchNorm／InstanceNorm／LayerNorm。
- v7 以前是固定運算與固定融合組合的 **legacy API**；v8 起改為 **Graph API**：由使用者描述運算圖（dataflow graph），cuDNN 再挑選並設定 engine 執行。
- 官方 C API 之外另有開源 C++ **frontend**（只涵蓋 graph API）。

## 官方內容（節錄）
- Convolution forward and backward, including cross-correlation
- Matrix multiplication
- Pooling forward and backward
- Softmax forward and backward
- Neuron activations forward and backward: relu, tanh, sigmoid, elu, gelu, softplus, swish
- Arithmetic, mathematical, relational, and logical pointwise operations (including various flavors of forward and backward neuron activations)
- Tensor transformation functions
- LRN, LCN, batch normalization, instance normalization, and layer normalization forward and backward
Beyond just providing performant implementations of individual operations, the library also supports a flexible set of multi-operation fusion patterns for further optimization. The goal is to achieve the best available performance on NVIDIA GPUs for important deep learning use cases.

In cuDNN version 7 and older, the API was designed to support a fixed set of operations and fusion patterns. We informally call this the “legacy API”. Starting in cuDNN version 8, to address the quickly expanding set of popular fusion patterns, we added a graph API, which allows the user to express a computation by defining an operation graph, rather than by selecting from a fi…

Note that while the cuDNN library exposes a C API, we also provide an open source C++ layer which wraps the C API and is considered more convenient for most users. It is, however, limited to just the graph API, and does not support the legacy API.


---
上一章：（首章）｜索引：[[cuDNN/v8.9.7/DeveloperGuide/_index|索引]]｜下一章：[[cuDNN897-DG-Ch02-CoreConcepts]]
