---
title: cuDNN Latest Operations 08 - Matmul
source: https://docs.nvidia.com/cudnn/operations/Matmul
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Matmul」（Operations）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Operations
tags:
  - cuDNN
  - nvidia
  - GPU
  - Operations
  - latest
---

# 8. Matmul

> 官方頁面：<https://docs.nvidia.com/cudnn/operations/Matmul>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版 Graph API 概念：[[cuDNN940-DG-Ch03-GraphAPI]]、[[cuDNN897-DG-Ch03-GraphAPI]]。

The Matmul operation computes:

$$ C[M, N] = A[M, K] * B[K, N] $$

Last two dimensions of input dimensions are interpreted as M, N, K. All other preceding dimensions are interpreted as batch dimensions. The operation also has broadcasting capabilities which are described in [cudnn backend's matmul operation](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html#cudnn-backend-operation-matmul-descriptor).

## C++ API

```cpp
std::shared_ptr<Tensor_attributes>
Matmul(std::shared_ptr<Tensor_attributes> a, std::shared_ptr<Tensor_attributes> b, Matmul_attributes);
```

Matmul attributes is a lightweight structure with setters:  
```cpp
Matmul_attributes&
set_name(std::string const&)

Matmul_attributes&
set_compute_data_type(DataType_t value)
```
## Python API

- matmul
    - A
    - B
    - name
    - compute_data_type

---
上一篇：[[cuDNNlatest-OP-07-LinearAttention]]｜索引：[[cuDNN/latest/Operations/_index|索引]]｜下一篇：[[cuDNNlatest-OP-09-MoeGroupedMatmul]]
