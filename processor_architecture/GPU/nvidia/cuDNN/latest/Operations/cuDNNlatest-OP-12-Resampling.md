---
title: cuDNN Latest Operations 12 - Resampling
source: https://docs.nvidia.com/cudnn/operations/Resampling
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Resampling」（Operations）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Operations
tags:
  - cuDNN
  - nvidia
  - GPU
  - Operations
  - latest
---

# 12. Resampling

> 官方頁面：<https://docs.nvidia.com/cudnn/operations/Resampling>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版 Graph API 概念：[[cuDNN940-DG-Ch03-GraphAPI]]、[[cuDNN897-DG-Ch03-GraphAPI]]。

## Resampling Forward

The resample operation represents the resampling of the spatial dimensions of an image to a desired value.

The output array contains two tensors:

- The resampled output tensor.
- The computed index tensor.

> **Note:** The index tensor is only output in training mode of max pooling. It can be fed to backward pass for faster performance.

### Resample Attributes

The Resample_attributes class is used to configure the resampling operation. It provides the following setters:

```cpp
# The resampling mode, such as average pooling, max pooling, bi-linear, or cubic.
auto set_resampling_mode(ResampleMode_t const& value) -> Resample_attributes&;

# The padding mode, such as zero or neg infinity.
auto set_padding_mode(PaddingMode_t const& value) -> Resample_attributes&;

# The window size to be used for the resampling operation.
auto set_window(std::vector<int64_t> const& value) -> Resample_attributes&;
auto set_window(std::vector<cudnnFraction_t> const& value) -> Resample_attributes&;

# The stride values to be used for the resampling operation.
auto set_stride(std::vector<int64_t> const& value) -> Resample_attributes&;
auto set_stride(std::vector<cudnnFraction_t> const& value) -> Resample_attributes&;

# The padding values to be applied before and after the resampling input.
auto set_pre_padding(std::vector<int64_t> const& value) -> Resample_attributes&;
auto set_pre_padding(std::vector<cudnnFraction_t> const& value) -> Resample_attributes&;
auto set_post_padding(std::vector<int64_t> const& value) -> Resample_attributes&;
auto set_post_padding(std::vector<cudnnFraction_t> const& value) -> Resample_attributes&;

# Indicates that index should be generated (such as during training).
# If false, the index output will be nullptr.
auto set_generate_index(bool const value) -> Resample_attributes&;

# DEPRECATED.
# Calls set_generate_index(!value) (note the negation of `value`).
auto set_is_inference(bool const value) -> Resample_attributes&;
```

For more information on exact support surfaces across different versions, refer to [ResampleFwd runtime fusion engine](https://docs.nvidia.com/cudnn/latest/developer/graph-api#resamplefwd) in the *Frontend Developer Guide*.

Python API for resampling forward will be supported soon.

## Resampling Backward

To be supported soon.

---
上一篇：[[cuDNNlatest-OP-11-Pointwise]]｜索引：[[cuDNN/latest/Operations/_index|索引]]｜下一篇：[[cuDNNlatest-OP-13-Reshape]]
