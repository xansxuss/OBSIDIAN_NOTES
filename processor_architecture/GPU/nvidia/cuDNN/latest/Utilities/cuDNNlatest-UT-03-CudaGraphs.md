---
title: cuDNN Latest Utilities 03 - CUDA Graphs
source: https://docs.nvidia.com/cudnn/utilities/cuda-graphs
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「CUDA Graphs」（Utilities）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Utilities
tags:
  - cuDNN
  - nvidia
  - GPU
  - Utilities
  - latest
---

# 3. CUDA Graphs

> 官方頁面：<https://docs.nvidia.com/cudnn/utilities/cuda-graphs>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 相關：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]（CUDA Graphs 等執行模型）。

## `populate_cuda_graph`

The `populate_cuda_graph` function is a member function of the `Graph` class. It is used to populate a CUDA graph with the necessary data and operations.

### Parameters

- `handle`: A cuDNN handle.
- `uid_to_device_ptrs`: A map of tensor UIDs to device pointers.
- `workspace`: A pointer to the workspace memory.
- `cudnn_cuda_graph`: A pointer to the CUDA graph.

### Return Value

- An `error_t` object indicating the success or failure of the function.

## `update_cuda_graph`

The `update_cuda_graph` function is a member function of the `Graph` class. It is used to update a CUDA graph with the necessary data and operations.

### Parameters

- `handle`: A cuDNN handle.
- `uid_to_device_ptrs`: A map of tensor UIDs to device pointers.
- `workspace`: A pointer to the workspace memory.
- `cudnn_cuda_graph`: A pointer to the CUDA graph.

### Return Value

- An `error_t` object indicating the success or failure of the function.

---
上一篇：[[cuDNNlatest-UT-02-AddingTorchCustomOps]]｜索引：[[cuDNN/latest/Utilities/_index|索引]]｜下一篇：[[cuDNNlatest-UT-04-CustomExecutionPlan]]
