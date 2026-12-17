---
title: "CUDA Programming Guide Ch13 - Mathematical Functions"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#mathematical-functions"
author: ""
published: ""
created: 2026-11-07
description: "說明 CUDA 裝置端數學函式的 ULP 誤差範圍、intrinsic 加速函式、捨入模式與 -use_fast_math 編譯選項。"
categorization: "GPU/CUDA/數學運算"
tags:
  - CUDA
  - 數學函式
  - ULP誤差
  - intrinsic
  - 浮點精度
---

## 13.1 概述

CUDA 裝置支援 C/C++ 標準數學函式（`<math.h>`），但浮點精度與 CPU 實作不同。程式設計師需了解：
- **ULP 誤差（Units in the Last Place）**：衡量與精確值的最大偏差
- **IEEE 754 合規性**：部分操作在 GPU 上不嚴格遵守 IEEE 754
- **效能 vs 精度**：可用 intrinsic 函式換取速度

---

## 13.2 單精度浮點數（Single-Precision）

### 標準函式 ULP 誤差

| 函式 | ULP 誤差上限 |
|------|------------|
| `x+y`, `x*y`, `x/y` | 0（IEEE 754，CC≥2 且 -prec-div=true） |
| `sqrt(x)` | 0（CC≥2 且 -prec-sqrt=true，預設開啟） |
| `fma(x,y,z)` | 0（fused multiply-add，IEEE 754） |
| `sin(x)`, `cos(x)` | 2 |
| `tan(x)` | 4 |
| `exp(x)`, `exp2(x)` | 2 |
| `log(x)`, `log2(x)`, `log10(x)` | 1 |
| `pow(x,y)` | 8 |
| `atan2(x,y)` | 3 |
| `ceil`, `floor`, `trunc`, `round` | 0 |

> **注意**：Compute Capability < 2 的裝置，`fdividef(x,y)` 在 |x|, |y| > 2^126 時有精度問題。

### 使用 `--prec-div` 與 `--prec-sqrt`
```bash
# 預設：-prec-div=true -prec-sqrt=true（符合 IEEE 754）
nvcc kernel.cu

# 關閉嚴格精度（速度更快）
nvcc kernel.cu -prec-div=false -prec-sqrt=false
```

---

## 13.3 雙精度浮點數（Double-Precision）

### 標準函式 ULP 誤差

| 函式 | ULP 誤差上限 |
|------|------------|
| `x+y`, `x*y`, `fma(x,y,z)` | 0（IEEE 754） |
| `x/y`, `sqrt(x)` | 0（IEEE 754） |
| `exp(x)`, `exp2(x)` | 1 |
| `log(x)`, `log2(x)` | 1 |
| `sin(x)`, `cos(x)`, `tan(x)` | 2 |
| `tgamma(x)` | 10 |
| `lgamma(x)` | 10 |

雙精度 `+`, `-`, `*`, `/`, `sqrt` 完全符合 IEEE 754（round-to-nearest-even）。

---

## 13.4 Intrinsic 加速函式

以雙底線前綴呼叫，速度更快但精度更低：

| Intrinsic 函式 | 說明 | ULP 誤差 |
|---------------|------|---------|
| `__sinf(x)` | 快速 sin | ~2 |
| `__cosf(x)` | 快速 cos | ~2 |
| `__expf(x)` | 快速 exp | ~2 |
| `__logf(x)` | 快速 log | ~1 |
| `__powf(x,y)` | 快速 pow | ~8 |
| `__fdividef(x,y)` | 快速除法 | ~2（精確範圍內） |
| `__sqrtf(x)` | 快速 sqrt | ~1 |
| `__rsqrtf(x)` | 快速 1/sqrt | ~2 |

```cuda
__global__ void kernel(float* data, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        // 使用 intrinsic：速度約快 2x，精度略低
        data[idx] = __sinf(data[idx]) * __expf(-data[idx] * data[idx]);
    }
}
```

---

## 13.5 `-use_fast_math` 編譯選項

等同於同時啟用多個優化，自動將標準函式映射至 intrinsic：

```bash
nvcc kernel.cu -use_fast_math
```

**等效於同時設定：**
- `-prec-div=false`（快速除法）
- `-prec-sqrt=false`（快速 sqrt）
- `--ftz=true`（subnormal flush-to-zero）
- `--fmad=true`（允許 FMAD 合併）

**映射關係：**
| 標準函式 | 映射至 |
|---------|--------|
| `sinf` | `__sinf` |
| `cosf` | `__cosf` |
| `expf` | `__expf` |
| `logf` | `__logf` |
| `sqrtf` | `__sqrtf` |

> ⚠️ **警告**：`-use_fast_math` 可能影響需要嚴格 IEEE 754 合規的數值演算法（如疊代求解器、蒙特卡羅方法）。建議只對效能關鍵且可容忍精度損失的 kernel 使用。

---

## 13.6 捨入模式（Rounding Modes）

CUDA 支援 IEEE 754 四種捨入模式，透過函式後綴指定：

| 後綴 | 捨入模式 | 說明 |
|------|---------|------|
| `_rn` | Round-to-nearest-even | 預設（四捨六入五取偶） |
| `_rz` | Round-toward-zero | 截斷 |
| `_ru` | Round-up（+∞） | 向正無限大 |
| `_rd` | Round-down（-∞） | 向負無限大 |

```cuda
__global__ void roundingExample(float a, float b, float* out) {
    out[0] = __fadd_rn(a, b);  // 最近偶數捨入加法
    out[1] = __fadd_rz(a, b);  // 截斷加法
    out[2] = __fadd_ru(a, b);  // 向上捨入加法
    out[3] = __fadd_rd(a, b);  // 向下捨入加法

    // 明確指定捨入的乘法
    out[4] = __fmul_rn(a, b);
    out[5] = __dmul_rn((double)a, (double)b);  // 雙精度
}
```

### 防止 FMAD 合併

當編譯器合併 `a*b+c` 為 FMA 操作（改變捨入行為）時，可用明確捨入函式阻止：

```cuda
// 編譯器可能將以下合併為單一 FMA（不同捨入語意）
float result = a * b + c;

// 明確指定兩次獨立捨入操作：
float result = __fadd_rn(__fmul_rn(a, b), c);
```

---

## 13.7 `rintf()` vs `roundf()`

在 CUDA 裝置上，兩者行為不同且效能差異顯著：

| 函式 | 語意 | 裝置指令數 |
|------|------|----------|
| `rintf(x)` | 捨入至最近整數（ties to even） | **1 指令** |
| `roundf(x)` | 四捨五入（ties away from zero） | ~**4 指令** |

```cuda
// 推薦：使用 rintf（單一指令）
int i = (int)rintf(3.5f);  // → 4（rounds to even: 4）
int j = (int)rintf(2.5f);  // → 2（rounds to even: 2）

// 避免在效能關鍵路徑：roundf 需多個指令
int k = (int)roundf(3.5f); // → 4（always away from zero）
int l = (int)roundf(2.5f); // → 3（always away from zero）
```

> **最佳實踐**：除非語意上需要「ties away from zero」，優先使用 `rintf`/`rint` 以獲得最佳效能。

---

## 13.8 特殊值處理

CUDA 遵循 IEEE 754 特殊值規則：

```cuda
// NaN 傳播
float nan_val = sqrtf(-1.0f);    // NaN
float result  = nan_val + 1.0f;  // NaN

// 無限大
float inf_val = 1.0f / 0.0f;    // +Inf（需 -prec-div=false 或不同路徑）
float neg_inf = logf(0.0f);     // -Inf

// 檢查特殊值
bool is_nan = isnan(result);
bool is_inf = isinf(inf_val);
```

---

## 相關章節

- [[CUDA-Programming-Guide-05-PerformanceGuidelines]]：效能最佳化整體策略
- [[CUDA-Programming-Guide-15-TextureFetching]]：紋理採樣的浮點運算
- CUDA Math API 完整參考：[https://docs.nvidia.com/cuda/cuda-math-api/](https://docs.nvidia.com/cuda/cuda-math-api/)
