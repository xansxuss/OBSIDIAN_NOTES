---
title: CUDA NVRTC Ch07 - Interfacing With Template Host Code
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#interfacing-with-template-host-code
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 用 nvrtcGetTypeName 取得 host 模板型別的原始碼名稱，以此實例化 __global__ 模板並取得 mangled 名稱
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - templates
  - nvrtcGetTypeName
  - nvidia
---

# 第 7 章 Interfacing With Template Host Code

> 官方章節：7. Interfacing With Template Host Code（7.1 Template Host Code Example）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 完整範例：[[CUDA-NVRTC-Ch12-ExampleGetTypeName]]

## 使用情境
想依 **host 端的模板參數** 在 device 碼中實例化 `__global__` 函式模板時：

1. 用 `nvrtcGetTypeName` 取得 host 型別的**原始碼層級名稱字串**；
2. 把它組成 `f3<型別名>` 的 name expression；
3. 用 `nvrtcAddNameExpression`／`nvrtcGetLoweredName`（見 [[CUDA-NVRTC-Ch06-AccessingLoweredNames]]）取得該實例化的 mangled 名稱。

## 前置條件
- `nvrtcGetTypeName` 以 inline 形式定義在 NVRTC 標頭中，**只在巨集 `NVRTC_GET_TYPE_NAME` 定義為非 0 時可用**。
- 它呼叫 host 函式 `abi::__cxa_demangle`（gcc/clang）或 `UnDecorateSymbolName`（cl.exe），可能需要額外指定標頭路徑與函式庫（Windows 需連 `DbgHelp.lib`；見 [[CUDA-NVRTC-Ch12-ExampleGetTypeName]] 的建置指令）。

## 7.1 Template Host Code Example（官方範例片段）

GPU 端：

```cpp
const char *gpu_program = "                                       \n\
namespace N1 { struct S1_t { int i; double d; }; }                \n\
template<typename T>                                              \n\
__global__ void f3(int *result) { *result = sizeof(T); }          \n";
```

Host 端依型別 `T` 組出 kernel 名稱：

```cpp
template <typename T>
std::string getKernelNameForType(void)
{
    std::string type_name;
    NVRTC_SAFE_CALL(nvrtcGetTypeName<T>(&type_name));   // 例如 "int"、"N1::S1_t"
    return std::string("f3<") + type_name + ">";
}

name_vec.push_back(getKernelNameForType<int>());
name_vec.push_back(getKernelNameForType<double>());
name_vec.push_back(getKernelNameForType<N1::S1_t>());
for (auto &s : name_vec) NVRTC_SAFE_CALL(nvrtcAddNameExpression(prog, s.c_str()));
```

編譯並載入 PTX 後：

```cpp
const char *name;
NVRTC_SAFE_CALL(nvrtcGetLoweredName(prog, name_vec[i].c_str(), &name)); // 編譯後、銷毀前
CUfunction kernel;
CUDA_SAFE_CALL(cuModuleGetFunction(&kernel, module, name));
// 之後 cuLaunchKernel(kernel, 1,1,1, 1,1,1, 0, NULL, args, 0);
```

> 官方範例的提醒：`N1::S1_t` 必須同時在 GPU 程式字串與 host 碼中各自定義；理想上應放進兩邊共用的標頭。

上一章：[[CUDA-NVRTC-Ch06-AccessingLoweredNames]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch08-VersioningScheme]]
