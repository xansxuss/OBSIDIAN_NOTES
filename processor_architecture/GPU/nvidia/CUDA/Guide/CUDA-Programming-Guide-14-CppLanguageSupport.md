---
title: "CUDA Programming Guide Ch14 - C++ Language Support"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#c-language-support"
author: ""
published: ""
created: 2026-11-07
description: "說明 CUDA 裝置端 C++ 語言支援程度、限制條件、Extended Lambda 與 Polymorphic Function Wrapper。"
categorization: "GPU/CUDA/C++語言支援"
tags:
  - CUDA
  - CPP
  - ExtendedLambda
  - nvcc
  - 語言限制
---

## 14.1 概述

CUDA 透過 `nvcc` 編譯器前端模擬 host compiler 的 C++ 行為，支援 C++ ISO/IEC 14882:2003/2011/2014/2017 標準，並以 CUDA 專用擴充功能加以延伸。

| C++ 版本 | nvcc 支援 |
|---------|---------|
| C++11 | nvcc 7.0+ |
| C++14 | nvcc 9.0+ |
| C++17 | nvcc 11.0+ |
| C++20 | nvcc 12.0+ |

---

## 14.2 C++11 主要語言特性支援（裝置端）

以下特性自 nvcc 7.0 起支援於裝置端：

- **Rvalue references**（N2118）：移動語意
- **Variadic templates**（N2242）：可變參數模板
- **Lambda expressions**（N2927）：匿名函式
- **`auto` 型別推導**（N1984）
- **`decltype`**（N2343）
- **Range-based for**（N2755）
- **`constexpr`**（N2235）：編譯期常數
- **`nullptr`**（N2431）
- **Strongly-typed enums**（`enum class`）
- **`static_assert`**（N1720）
- **Alias templates**（`using` 型別別名）
- **`override`/`final`** 虛擬函式修飾

---

## 14.3 C++14 / C++17 / C++20 支援

- **C++14**（nvcc 9.0+）：泛型 lambda、變數模板、`[[deprecated]]`
- **C++17**（nvcc 11.0+）：折疊表達式、constexpr if、structured bindings
- **C++20**（nvcc 12.0+）：所有特性，含 concepts、ranges、coroutines（有限制）

---

## 14.4 重要限制（Restrictions）

### 14.4.1 Host Compiler 擴充功能

- Host compiler 特定擴充不支援於裝置端
- `__Complex` 型別：僅限 host 端
- `__int128`：裝置端支援（需 host compiler 也支援）
- `__float128`：僅限 host 端（64-bit x86 Linux）

### 14.4.2 `__CUDA_ARCH__` 預處理器符號

`__global__` 函式和 `__device__` 變數的型別簽名**不能**依賴 `__CUDA_ARCH__`：

```cpp
// ❌ 錯誤：型別依賴 __CUDA_ARCH__
#if !defined(__CUDA_ARCH__)
typedef int mytype;
#else
typedef double mytype;
#endif
__device__ mytype xxx;      // error
__global__ void foo(mytype in, mytype *ptr); // error

// ❌ 分離編譯中，定義的存在不能依賴 __CUDA_ARCH__
#if !defined(__CUDA_ARCH__)
void foo(void) { }  // error in separate compilation
#endif
```

### 14.4.3 `__global__` 函式參數

- 透過 constant memory 傳遞：**Volta+** 上限 32,764 bytes；舊架構 4 KB
- **不支援**可變參數（`va_args`）
- **不支援** pass-by-reference
- 分離編譯模式下：參數和回傳型別在該 translation unit 中必須是完整型別

```cpp
// ❌ 分離編譯錯誤示例
// first.cu
struct S;  // 不完整型別
__device__ void foo(S);    // error: incomplete type
__device__ auto *ptr = foo;

// second.cu
struct S { int x; };
__device__ void foo(S) { } // 定義在別處
```

### 14.4.4 `__global__` 函式參數處理（非 trivially copyable）

從 host 端 launch 時，非 trivially copyable 型別不遵循標準 C++ model：
1. **用 memcpy 取代 copy constructor**
2. 用 `~T()` 解構，但 destructor 不呼叫（用 placement new + explicit destructor）

> ⚠️ 使用者必須確保此行為不影響程式正確性。

### 14.4.5 外部連結（External Linkage）

```cpp
// 裝置端呼叫 extern 函式，只允許定義在同一編譯單元（或 relocatable device code）
extern __device__ void bar();  // 必須在同檔案或 nvlink 連結
```

### 14.4.6 Implicitly-declared 函式的執行空間推導

隱式宣告或首次宣告即 defaulted 的函式，其 `__host__`/`__device__` 為所有呼叫者執行空間的聯集：

```cpp
class Base {
  __host__ __device__ Base(void) : x(10) {}
  int x;
};

class Derived : public Base { int y; };  // 隱式建構子
class Other   : public Base { int z; };

__device__ void foo(void) { Derived D1; Other D2; }
__host__   void bar(void) {              Other D3; }

// Derived::Derived → __device__（只有 foo 呼叫）
// Other::Other    → __host__ __device__（foo 和 bar 都呼叫）
```

---

## 14.5 Polymorphic Function Wrappers（`nvstd::function`）

`#include <nvfunctional>` 提供 `nvstd::function`，可在 host 和 device 端使用：

```cpp
#include <nvfunctional>

__device__ int foo_d()    { return 1; }
__host__ __device__ int foo_hd() { return 2; }
__host__ int foo_h()      { return 3; }

__global__ void kernel(int *result) {
    nvstd::function<int()> fn1 = foo_d;
    nvstd::function<int()> fn2 = foo_hd;
    nvstd::function<int()> fn3 = []() { return 10; };
    *result = fn1() + fn2() + fn3();  // 1+2+10 = 13
}
```

**限制：**
- host 端 `nvstd::function` 不能以 `__device__` 函式初始化
- device 端 `nvstd::function` 不能以 `__host__` 函式初始化
- **不能**在執行期跨 host/device 傳遞 `nvstd::function`
- 不能作為從 host 端 launch 的 `__global__` 函式參數型別

---

## 14.6 Extended Lambdas

需要 nvcc flag `--extended-lambda`，允許在 lambda 中使用執行空間標記：

```bash
nvcc --extended-lambda kernel.cu
```

### 定義

- **Extended `__device__` lambda**：在 `__host__` 或 `__host__ __device__` 函式的作用域內，以 `__device__` 明確標記的 lambda
- **Extended `__host__ __device__` lambda**：同上，以 `__host__ __device__` 標記

```cpp
void foo_host(void) {
    auto lam1 = [] { };                    // 非 extended lambda（無標記）
    auto lam2 = [] __device__ { };         // Extended __device__ lambda ✅
    auto lam3 = [] __host__ __device__ {}; // Extended __host__ __device__ lambda ✅
    auto lam4 = [] __host__ { };           // 非 extended（僅 __host__）
}

__device__ void foo_device(void) {
    // 以下皆非 extended lambda（封閉函式是 __device__，不是 __host__）
    auto lam1 = [] { };
    auto lam2 = [] __device__ { };
}
```

### 型別 Traits

```cpp
#define IS_D_LAMBDA(X)   __nv_is_extended_device_lambda_closure_type(X)
#define IS_HD_LAMBDA(X)  __nv_is_extended_host_device_lambda_closure_type(X)

auto lam = [] __device__ { };
static_assert(IS_D_LAMBDA(decltype(lam)), "should be extended device lambda");
```

### Extended Lambda 作為 `__global__` 模板參數

```cpp
template<typename F>
__global__ void apply(F func, float* data, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) data[i] = func(data[i]);
}

void launch(float* d_data, int n) {
    auto transform = [] __device__ (float x) { return x * x; };
    apply<<<(n+255)/256, 256>>>(transform, d_data, n);
}
```

### Extended Lambda 的限制

- 不能在 `__global__` 函式或其他 extended lambda 內定義
- 不能在封閉型別的 static member function 中定義
- 不能作為 default argument
- 封閉函式不能是 `__device__` 或 `__global__` 函式

---

## 14.7 命名空間

```cpp
// ❌ 不允許在全域 cuda:: 命名空間中加入符號
namespace cuda {
    __device__ void myFunc() {}  // error: cuda is reserved
}

// ✅ 可以在全域範圍 using 其他命名空間
namespace utils { __device__ void helper() {} }
using namespace utils;  // OK in device code
```

---

## 相關章節

- [[CUDA-Programming-Guide-02-ProgrammingModel]]：`__global__`/`__device__` 執行空間
- [[CUDA-Programming-Guide-17-DriverAPI]]：在 Driver API 中使用 PTX 和模組
- NVCC 編譯器文件：[https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
