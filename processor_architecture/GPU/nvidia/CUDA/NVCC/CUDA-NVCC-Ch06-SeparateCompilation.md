---
title: CUDA NVCC Ch06 - Using Separate Compilation in CUDA
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#using-separate-compilation-in-cuda
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 跨檔案的 device 程式碼編譯：-dc、nvlink、device LTO，以及目的檔相容性、JIT 連結與 __CUDA_ARCH__ 的陷阱
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - separate-compilation
  - nvlink
  - lto
  - nvidia
---

# 第 6 章 Using Separate Compilation in CUDA

> 官方章節：6. Using Separate Compilation in CUDA（6.1 Code Changes、6.2 NVCC Options、6.3 Libraries、6.4 Examples、6.5 Optimization、6.6 Potential Issues）
> 索引：[[NVCC/_index|NVCC 索引]]
> 相關：[[CUDA-Programming-Guide-09-DynamicParallelism]]（device runtime 需要 `cudadevrt`）、[[CUDA-NVCC-Ch04-CommandOptions]] §4.2.2／§4.2.7.4

CUDA 5.0 之前無法跨檔呼叫 device 函式或存取 device 變數（**whole program compilation**）。CUDA 5.0 起支援 device 碼的 separate compilation，但**預設仍是 whole program 模式**，需用新選項啟用。

## 6.1 Code Changes for Separate Compilation

- 規則與 host 碼相同：用 `extern`／`static` 控制符號可見度。
- 以前 `extern` 在 CUDA 碼中被忽略，現在**會被遵守**。
- 用 `static` 可讓不同檔案中有同名 device 符號。因此「以字串名稱引用符號」的 CUDA API 呼叫已被**棄用**，應改以**位址**引用符號。

## 6.2 NVCC Options for Separate Compilation

- 整程式編譯：把**可執行** device 碼嵌入 host 目的檔。
- 分離編譯：嵌入 **relocatable** device 碼，並執行 **nvlink**（device linker）把所有 device 碼連在一起；nvlink 的輸出再與所有 host 目的檔由 host linker 連成最終可執行檔。

| 選項 | 作用 |
|------|------|
| `--relocatable-device-code` (`-rdc`) | 控制產生 relocatable 或 executable device 碼 |
| `--device-c` (`-dc`) | `-rdc=true --compile` 的簡寫（編到 host 目的檔且保留 relocatable device 碼）|
| `--device-link` (`-dlink`) | 只呼叫 device linker，輸出含可執行 device 碼的 host 目的檔，需再交給 host linker |
| 直接 `nvcc <objects>` | 隱含呼叫 device 與 host linker（device linker 看不到 relocatable 碼時什麼都不做）|

```
a.cu ─(-dc)→ a.o ┐
b.cu ─(-dc)→ b.o ┼─(nvlink：device link)→ 含可執行 device 碼的目的檔 ┐
                 └─────────────(host 目的檔)───────────────────────┴─(host linker)→ 可執行檔
```

## 6.3 Libraries

- device linker 可讀**靜態** host 函式庫格式（Linux/Mac 的 `.a`、Windows 的 `.lib`），**忽略動態庫**（`.so`／`.dll`）。
- `--library` 與 `--library-path` 會同時傳給 device 與 host linker；`--library` 的名稱不含副檔名。
- 注意：**device linker 會忽略不含 relocatable device code 的目的檔**。

```bash
nvcc --gpu-architecture=sm_50 a.o b.o --library-path=<path> --library=foo
# Windows 也可直接寫完整檔名（含副檔名）而不用 --library
nvcc --gpu-architecture=sm_50 a.obj b.obj foo.lib --library-path=<path>
```

## 6.4 Examples

範例程式（三個檔案）：

```cpp
//---------- b.h ----------
#define N 8
extern __device__ int g[N];     // 跨檔共用的 device 全域陣列（extern 宣告）
extern __device__ void bar(void); // 跨檔呼叫的 device 函式
```

```cpp
//---------- b.cu ----------
#include "b.h"
__device__ int g[N];            // 在此檔定義
__device__ void bar (void)
{
 g[threadIdx.x]++;              // 每個執行緒對自己的元素 +1
}
```

```cpp
//---------- a.cu ----------
#include <stdio.h>
#include "b.h"
__global__ void foo (void) {
 __shared__ int a[N];
 a[threadIdx.x] = threadIdx.x;
 __syncthreads();
 g[threadIdx.x] = a[blockDim.x - threadIdx.x - 1];  // 反向寫入
 bar();                                              // 跨檔呼叫
}
int main (void) {
 unsigned int i;
 int *dg, hg[N];
 int sum = 0;
 foo<<<1, N>>>();
 if(cudaGetSymbolAddress((void**)&dg, g)){           // 以「位址」取得符號（見 6.1）
   printf("couldn't get the symbol addr\n");
   return 1;
 }
 if(cudaMemcpy(hg, dg, N * sizeof(int), cudaMemcpyDeviceToHost)){
   printf("couldn't memcpy\n");
   return 1;
 }
 for (i = 0; i < N; i++) {
   sum += hg[i];
 }
 if (sum == 36) {                                    // (0..7 反向 + 1) 之和 = 36
   printf("PASSED\n");
 } else {
   printf("FAILED (%d)\n", sum);
 }
 return 0;
}
```

編譯方式（Linux）：

```bash
# 一般流程：先分別編成 relocatable 目的檔，再一次連結（隱含 device + host link）
nvcc --gpu-architecture=sm_50 --device-c a.cu b.cu
nvcc --gpu-architecture=sm_50 a.o b.o

# 手動分離 device linker 與 host linker
nvcc --gpu-architecture=sm_50 --device-c a.cu b.cu
nvcc --gpu-architecture=sm_50 --device-link a.o b.o --output-file link.o
g++ a.o b.o link.o --library-path=<path> --library=cudart
```

> **所有目標架構都必須傳給 device linker**，因為它決定最終可執行檔包含什麼（某些目的檔或函式庫可能含多個架構的 device 碼，連結步驟再從中挑選）。

```bash
# 若要用 driver API 載入連結後的 cubin，只產生 cubin
nvcc --gpu-architecture=sm_50 --device-link a.o b.o --cubin --output-file link.cubin

# 放進函式庫（只支援靜態庫）
nvcc --gpu-architecture=sm_50 --device-c a.cu b.cu
nvcc --lib a.o b.o --output-file test.a
nvcc --gpu-architecture=sm_50 test.a

# PTX 檔也可先編成 host 目的檔再連結
nvcc --gpu-architecture=sm_50 --device-c a.ptx

# 函式庫 + host linker + dynamic parallelism
nvcc --gpu-architecture=sm_50 --device-c a.cu b.cu
nvcc --gpu-architecture=sm_50 --device-link a.o b.o --output-file link.o
nvcc --lib --output-file libgpu.a a.o b.o link.o
g++ host.o --library=gpu --library-path=<path> \
    --library=cudadevrt --library=cudart
```

- 同一個 host 可執行檔可以有**多次獨立的 device link**，但彼此**不能共用碼，也不能共用位址**（例如不能把一個 device 可執行檔裡的函式位址傳給另一個，它們是不同位址空間；callback 位址只有在 device link 同時看到 caller 與 callee 時才能傳）。
- 動態平行（kernel 內啟動 kernel）需連結 `cudadevrt`，見 [[CUDA-Programming-Guide-09-DynamicParallelism]]。

## 6.5 Optimization Of Separate Compilation

- 分離編譯的效能可能不如整程式編譯（**無法跨檔 inline**）。
- 解法：**device 連結時最佳化（LTO）**，`--dlink-time-opt`（`-dlto`）。**編譯與連結都要指定**。只有部分檔案用 `-dlto` 時，那些檔案會一起連結並最佳化，其餘走一般分離編譯。
- 副作用：把部分編譯時間移到連結階段，超大型程式可能有可擴展性問題。
- 多架構（`-gencode`）時，編譯用 `-dc -gencode arch=compute_NN,code=lto_NN` 存中介 IR，連結時用 `-dlto` 指定架構。
- 自 CUDA 12.0 起，runtime LTO 可透過 **nvJitLink** 函式庫使用。

```bash
nvcc -dc -dlto -arch=sm_80 a.cu b.cu     # 編譯：存 LTO 中介碼
nvcc -dlto -arch=sm_80 a.o b.o -o app    # 連結：跨檔最佳化
```

## 6.6 Potential Separate Compilation Issues

### 6.6.1 Object Compatibility
- 只有**相同 ABI 版本、link 相容的 SM 目標架構、相同指標大小（32／64）**的 relocatable device 碼可以連結；linker 的 Toolkit 版本須 **≥ 目的檔的 Toolkit 版本**，否則連結錯誤。
- link 相容架構＝SASS 二進位可不經翻譯組合（如 `sm_52` 與 `sm_50`）。目的檔若為不同架構但有 PTX，device linker 會把 PTX JIT 成目標架構 cubin 後再連結。
- relocatable device code 需要 CUDA 5.0 以上。
- 使用 `-dlto` 時，LTOIR 只保證**同一主版本內**相容（12.0 與 12.1 可，12.1 與 11.6 不行）。
- kernel 若以 `__launch_bounds__` 或 `--maxrregcount` 限制暫存器數，則其呼叫的**所有函式不得超過該暫存器數**，否則連結錯誤。

### 6.6.2 JIT Linking Support
- JIT linking＝載入時隱含地**重新連結**：若 cubin 與載入時目標架構不符，driver 重新呼叫 device linker，先把各目的檔的 PTX JIT 成目標 cubin 再連結。找不到目標架構的 PTX 或 cubin → 連結失敗。
- **目前不支援**對 LTO 中介碼做隱含 JIT 連結，但可用 nvJitLink 明確連結。

### 6.6.3 Implicit CUDA Host Code
- 像 `b.cu` 這種只有 device 碼的檔案，其 `b.o` **仍要傳給 host linker**：只要 device 符號能從 host 端被存取（kernel 啟動或 `cudaGetSymbolAddress()` 等 API），就會產生隱含的 host 碼放在 `b.o`。
- JIT 連結要成功，所有 device 碼都必須傳給 host linker，否則可執行檔中沒有 JIT 連結所需的 device 碼。
- 通則：**device linker 與 host linker 必須看到同一批 host 目的檔**（純 host 檔不需給 device linker）。
- 症狀：錯誤訊息提到 `__cudaRegisterLinkedBinary_name` 呼叫未定義符號 `__fatbinwrap_name`。

### 6.6.4 Using `__CUDA_ARCH__`
- 分離編譯中，**不可在標頭中以 `__CUDA_ARCH__` 讓不同目的檔產生不同行為**，或必須保證所有目的檔都以相同 `compute_arch` 編譯。
- 標頭中的 weak 函式或 template 函式若行為取決於 `__CUDA_ARCH__`，不同 compute arch 編出的實例會衝突；連結時只會採用其中一份，行為取決於選到哪份。

```cpp
// a.h
template<typename T>
__device__ T* getptr(void)
{
#if __CUDA_ARCH__ == 500
  return NULL;            // sm_50 版：沒有位址
#else
  __shared__ T arr[256];
  return arr;
#endif
}
```

```bash
# a.cu、b.cu 都 include a.h 並實例化同型別 getptr；b.cu 預期非 NULL
nvcc --gpu-architecture=compute_50 --device-c a.cu   # a.o 內的 getptr 回傳 NULL
nvcc --gpu-architecture=compute_52 --device-c b.cu   # b.o 內的 getptr 回傳 arr
nvcc --gpu-architecture=sm_52 a.o b.o                # 只會留一份 → 行為不確定
```

解法：兩檔以同一 compute arch 編譯，或共用標頭函式中不要用 `__CUDA_ARCH__`。

### 6.6.5 Device Code in Libraries
- 若具非 weak 外部連結的 device 函式同時定義在函式庫與一般目的檔（或另一個函式庫）中，device linker 會報**重複定義**錯誤（與傳統 host linker 可能忽略函式庫中後出現的定義不同）。

上一章：[[CUDA-NVCC-Ch05-GPUCompilation]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch07-MiscellaneousUsage]]
