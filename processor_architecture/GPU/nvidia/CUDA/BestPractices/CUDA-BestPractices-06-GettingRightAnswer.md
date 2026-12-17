---
title: "CUDA C Best Practices Guide Ch06 - Getting the Right Answer"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#getting-the-right-answer"
author: ""
published: ""
created: 2026-11-07
description: "說明 CUDA 程式正確性驗證方法：reference comparison、unit testing，以及浮點精度問題（FMA、IEEE 754、x86 80-bit）。"
categorization: "GPU/CUDA/最佳實踐"
tags:
  - CUDA
  - BestPractices
  - 數值精度
  - 浮點運算
  - 除錯
  - IEEE754
---

## 6.1 驗證策略

### 6.1.1 Reference Comparison（參考值比對）

建立「已知正確」的 baseline 輸出，每次修改後與之比對：

```cpp
// 策略：CPU 版本 vs GPU 版本
void verify(float* cpu_result, float* gpu_result, int n, float epsilon = 1e-5f) {
    for (int i = 0; i < n; i++) {
        float diff = fabsf(cpu_result[i] - gpu_result[i]);
        if (diff > epsilon) {
            printf("MISMATCH at [%d]: cpu=%.8f gpu=%.8f diff=%.2e\n",
                   i, cpu_result[i], gpu_result[i], diff);
            return;
        }
    }
    printf("PASS: max diff within epsilon %.2e\n", epsilon);
}
```

**注意**：
- 並非所有演算法都需要逐位元相同（bitwise identical）
- 大多數情況下，在某個容差 epsilon 內相符即可
- 浮點運算順序不同會造成微小差異（這是正常的）

### 6.1.2 Unit Testing（單元測試）

將 kernel 拆解為小的 `__device__` 函式，分別測試：

```cuda
// ✅ 好的設計：可以獨立測試的 __device__ 函式
__device__ float computeForce(float r, float epsilon) {
    return -24.0f * epsilon * (2.0f * powf(r, -13.0f) - powf(r, -7.0f));
}

// ✅ 更好：定義為 __host__ __device__，CPU 和 GPU 都能測試
__host__ __device__ float computeForce(float r, float epsilon) {
    return -24.0f * epsilon * (2.0f * powf(r, -13.0f) - powf(r, -7.0f));
}

// ✅ 額外優點：CPU 和 GPU 路徑可共用同一實作，減少重複程式碼
__global__ void forceKernel(float* r, float* force, int n, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) force[i] = computeForce(r[i], eps);  // 共用 __host__ __device__ 函式
}
```

**測試策略：先測試 addressing logic**
```cuda
// 先驗證記憶體定址正確性，再加入主要計算
__global__ void testAddressing(float* out, int N, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int mem_idx = idx * stride;  // 測試這個定址是否正確
    if (mem_idx < N) out[mem_idx] = (float)mem_idx;  // 必須至少寫一個值
}
```

---

## 6.2 除錯工具

| 工具 | 平台 | 說明 |
|------|------|------|
| **cuda-gdb** | Linux/Mac | GNU Debugger 的 CUDA 移植版 |
| **Nsight Visual Studio** | Windows | VS 外掛，免費 |
| **Nsight Eclipse** | Linux | Eclipse 外掛 |
| 第三方 debugger | 多平台 | 見 developer.nvidia.com/debugging-solutions |

---

## 6.3 數值精度問題

### 6.3.1 單精度 vs 雙精度

- **單精度（float, 32-bit）**：CC 1.0+ 均支援
- **雙精度（double, 64-bit）**：CC 1.3+ 才有原生支援

相同計算用不同精度會得到**不同結果**，原因是捨入方式不同。

```cpp
// 比對時要用相同精度
// ❌ 錯誤：混用精度比對
float gpu_val = 1.0f / 3.0f;
double cpu_val = 1.0 / 3.0;
// 兩者不會完全相同

// ✅ 正確：指定容差，接受浮點差異
assert(fabsf(gpu_val - (float)cpu_val) < 1e-6f);
```

### 6.3.2 浮點加法不具結合律

```
(A + B) + C ≠ A + (B + C)（浮點數）
```

GPU 平行化改變了運算順序 → 結果與 CPU 序列版本可能有微小差異，這是**正常現象**，不是 bug。

**影響場景**：reduction（求和/max/min）操作特別明顯：
```cuda
// 不同執行順序（warp reduce 順序）可能導致微小差異
__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}
```

### 6.3.3 IEEE 754 合規性

CUDA 裝置遵循 IEEE 754，但有例外：

**FMA（Fused Multiply-Add）的影響：**
```cuda
// 編譯器可能將 a*b+c 合成為單一 FMA 指令
float result = a * b + c;
// FMA 只捨入一次（在最後），比分開運算（兩次捨入）更精確
// 但結果與 CPU 分開計算的結果可能不同
```

> 若需要與 CPU 完全一致，使用 `-fmad=false` 或 `__fmul_rn()` / `__fadd_rn()` 明確指定。

### 6.3.4 x86 80-bit 擴展精度

x86 FPU 預設使用 80-bit 擴展精度，與 GPU 的 64-bit 雙精度結果會有差異：

```c
// Linux：設定為 64-bit double 精度（與 GPU 一致）
#include <fenv.h>
fesetprec(FE_DBLPREC);  // Linux specific

// Windows：用 _controlfp
unsigned int cw;
_controlfp_s(&cw, _PC_64, _MCW_PC);
```

---

## 相關章節

- [[CUDA-BestPractices-08-PerformanceMetrics]]：效能量測工具
- [[CUDA-Programming-Guide-13-MathFunctions]]：ULP 誤差與捨入模式
- [[CUDA-BestPractices-11-InstructionOptimization]]：FMA 與精度控制
