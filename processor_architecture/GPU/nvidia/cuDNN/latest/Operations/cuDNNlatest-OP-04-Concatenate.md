---
title: cuDNN Latest Operations 04 - Concatenate
source: https://docs.nvidia.com/cudnn/operations/Concatenate
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Concatenate」（Operations）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Operations
tags:
  - cuDNN
  - nvidia
  - GPU
  - Operations
  - latest
---

# 4. Concatenate

> 官方頁面：<https://docs.nvidia.com/cudnn/operations/Concatenate>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版 Graph API 概念：[[cuDNN940-DG-Ch03-GraphAPI]]、[[cuDNN897-DG-Ch03-GraphAPI]]。

The Concatenate operation merges two or more tensors into one, along the specified axis.  The user may also specify an in-place merge.  The operation provides the capabilities of the [cudnn backend's concatenate operation](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-concat-descriptor).

## C++ API

```cpp
std::shared_ptr<Tensor_attributes>
concatenate(std::vector<std::shared_ptr<Tensor_attributes>>, Concatenate_attributes);
```

Concatenate attributes is a lightweight structure with inputs, outputs, and setters:

```cpp
std::vector<std::shared_ptr<Tensor_attributes>> inputs;

std::unordered_map<output_names, std::shared_ptr<Tensor_attributes>> outputs;

Concatenate_attributes&
set_axis(int64_t const value)

Concatenate_attributes&
set_in_place_index(int64_t const value)
```

## In-place concat (optional)

`set_in_place_index` is **optional**. When unset, the backend writes the concatenation result only into the output tensor. When set to index `k`, the concatenate operation may reuse the buffer of input `k` as documented for `CUDNN_ATTR_OPERATION_CONCAT_INPLACE_INDEX` (see the cuDNN backend concatenate descriptor). Callers must still provide a distinct output tensor in the graph API; layout and lifetime rules follow backend requirements for the chosen index.

## Python API

- `pygraph.concatenate(inputs, axis, name="", in_place_index=None)`
  - **inputs**: list of tensors to concatenate.
  - **axis**: dimension index to concatenate along.
  - **in_place_index**: optional `int`; omit for out-of-place behavior.

## Requirements

Graph concatenate lowering requires a sufficiently new cuDNN backend (see frontend release notes for the minimum version).

---
上一篇：[[cuDNNlatest-OP-03-CausalConv1d]]｜索引：[[cuDNN/latest/Operations/_index|索引]]｜下一篇：[[cuDNNlatest-OP-05-Convolutions]]
