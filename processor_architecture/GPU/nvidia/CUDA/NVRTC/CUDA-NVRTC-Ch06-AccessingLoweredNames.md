---
title: CUDA NVRTC Ch06 - Accessing Lowered Names
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#accessing-lowered-names
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 用 nvrtcAddNameExpression／nvrtcGetLoweredName 取得 mangled 後的 kernel 與 __device__／__constant__ 變數名稱
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - name-mangling
  - lowered-name
  - nvidia
---

# 第 6 章 Accessing Lowered Names

> 官方章節：6. Accessing Lowered Names（6.1 Example、6.2 Notes）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 完整範例：[[CUDA-NVRTC-Ch11-ExampleLoweredName]]

## 問題
- NVRTC 依 **IA64 ABI** 對 `__global__` 函式與 `__device__`／`__constant__` 變數做 name mangling。
- 用 Driver API 載入 PTX 時，kernel／變數必須以名稱查找，但 mangled 名稱難以手寫。
- 解法：NVRTC 提供「原始碼名稱 → mangled 名稱」的對應 API。

## 機制（兩個 API 搭配）
1. 把「**name expression**」（指向 `__global__` 函式或 `__device__`／`__constant__` 變數**位址**的字串）給 `nvrtcAddNameExpression`。
2. `nvrtcCompileProgram`：NVRTC 會把 name expression 字串**當成 C++ 常數運算式，附加在使用者程式結尾解析**；運算式必須是該函式／變數的位址。
3. 用**原本的 name expression** 呼叫 `nvrtcGetLoweredName`，取得指向 lowered name 的指標，用它在 Driver API 查找。

NVRTC 保證：凡是被 `nvrtcAddNameExpression` 引用過的 `__global__` 函式或 `__device__`／`__constant__` 變數，只要原始碼有定義，**一定會存在於產生的 PTX 中**（即使沒有其他使用）。

## 6.1 Example（官方範例片段）

GPU 端來源：

```cpp
const char *gpu_program = "                                      \n\
__device__ int V1;  // 由 host 設值                               \n\
static __global__ void f1(int *result) { *result = V1 + 10; }    \n\
namespace N1 { namespace N2 {                                    \n\
   __constant__ int V2;   // 由 host 設值                         \n\
   __global__ void f2(int *result) { *result = V2 + 20; }        \n\
} }                                                              \n\
template<typename T>                                             \n\
__global__ void f3(int *result) { *result = sizeof(T); }         \n";
```

Host 端註冊 name expression（必須在編譯**之前**）：

```cpp
kernel_name_vec.push_back("&f1");           // 靜態函式：取位址
kernel_name_vec.push_back("N1::N2::f2");    // 命名空間內
kernel_name_vec.push_back("f3<int>");       // 模板實例化
kernel_name_vec.push_back("f3<double>");
for (auto &s : kernel_name_vec) nvrtcAddNameExpression(prog, s.c_str());

variable_name_vec.push_back("&V1");
variable_name_vec.push_back("&N1::N2::V2");
for (auto &s : variable_name_vec) nvrtcAddNameExpression(prog, s.c_str());
```

編譯並載入後，取得 lowered name 並使用：

```cpp
const char *name;
nvrtcGetLoweredName(prog, "&V1", &name);                 // 編譯後、銷毀前
CUdeviceptr addr;
cuModuleGetGlobal(&addr, NULL, module, name);            // 用 mangled 名稱找變數
cuMemcpyHtoD(addr, &initial_value, sizeof(initial_value));

nvrtcGetLoweredName(prog, "f3<int>", &name);
CUfunction kernel;
cuModuleGetFunction(&kernel, module, name);              // 用 mangled 名稱找 kernel
```

## 6.2 Notes

| 注意事項 | 說明 |
|----------|------|
| **呼叫順序** | `nvrtcAddNameExpression` → `nvrtcCompileProgram` → `nvrtcGetLoweredName` → `nvrtcDestroyProgram`。因為 name expression 在程式結尾才被解析，**可能觸發模板實例化**，所以必須在編譯前加入；`nvrtcGetLoweredName` 回傳的指標由 NVRTC 擁有，銷毀 program 後即失效 |
| **字串必須完全相同** | 傳給 `nvrtcAddNameExpression` 與 `nvrtcGetLoweredName` 的字元要一致；`"foo"` 與 `"foo "`（多一個空白）視為不同 |
| **常數運算式** | 字串被當成 C++ 常數運算式解析；解析錯誤會導致編譯失敗，診斷寫在編譯 log；必須是 `__global__` 函式或 `__device__`／`__constant__` 變數的位址 |
| **重載函式位址** | 若有多個重載的 `__global__` 函式，name expression 要用**轉型**消歧義；但 C++11 之前常數運算式不允許轉型，所以要以 C++11 以上方言編譯（如 `-std=c++11`）|

重載消歧義範例：

```cpp
// GPU 碼：
//   __global__ void foo(int) { }
//   __global__ void foo(char) { }
// name expression：
"(void(*)(int))foo"      // 正確指定 foo(int)；程式需以 C++11 以上方言編譯
```

上一章：[[CUDA-NVRTC-Ch05-BasicUsage]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch07-TemplateHostCode]]
