---
title: cuDNN Latest Utilities 04 - Custom Execution Plan
source: https://docs.nvidia.com/cudnn/utilities/custom-execution-plan
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Custom Execution Plan」（Utilities）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Utilities
tags:
  - cuDNN
  - nvidia
  - GPU
  - Utilities
  - latest
---

# 4. Custom Execution Plan

> 官方頁面：<https://docs.nvidia.com/cudnn/utilities/custom-execution-plan>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 相關：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]（CUDA Graphs 等執行模型）。

Here is an example in C++ of creating a custom execution plan with a hard-coded engine and knobs. Refer to the corresponding C++ sample in [samples/cpp/misc/custom_plan.cpp](https://github.com/NVIDIA/cudnn-frontend/tree/main/samples/cpp/misc/custom_plan.cpp).

## Get the Engine Count
```text
inline error_t
get_engine_count(int64_t &count);
```
### Parameters

- `count`: number of engines [out parameter]

### Return Value
- An `error_t` object indicating the success or failure of the function.

## Get the Knobs Supported by an Engine
```cpp
inline error_t
get_knobs_for_engine(int64_t const engine, std::vector<Knob> &);
```
### Parameters

- `engine`: engine index
- `knobs`: list of knobs [out parameter]

### Return Value
- An `error_t` object indicating the success or failure of the function.

## Create Plan with a Particular Engine and Knobs
```cpp
error_t
create_execution_plan(int64_t const engine_id, std::unordered_map<KnobType_t, int64_t> const &knobs);
```
### Parameters

- `engine_id`: engine index
- `knobs`: knobs

### Return Value
- An `error_t` object indicating the success or failure of the function.

---
上一篇：[[cuDNNlatest-UT-03-CudaGraphs]]｜索引：[[cuDNN/latest/Utilities/_index|索引]]｜下一篇：[[cuDNNlatest-UT-05-DevicelessAheadOfTimeCompilation]]
