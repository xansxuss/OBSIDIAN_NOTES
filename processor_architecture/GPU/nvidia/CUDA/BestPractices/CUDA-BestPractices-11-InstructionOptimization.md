---
title: "CUDA C Best Practices Guide Ch11 - Instruction Optimization"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#instruction-optimization"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 指令級優化：算術指令選擇、Math Library 快速版本、除法取模替代方案、浮點精度編譯選項與 Global Memory 存取最小化。"
categorization: "GPU/CUDA/指令優化"
tags:
  - CUDA
  - BestPractices
  - 指令優化
  - 浮點精度
  - 算術優化
---

## 章節概覽

指令優化是在所有高階優化完成後才進行的低階優化，對熱點（Hot Spot）代碼特別有效。

> **原則**：先完成記憶體優化（Ch09）和執行配置優化（Ch10），再考慮指令優化。

---

## 11.1 算術指令

**基本原則**：優先使用 **Single-precision float**，效能最佳。

---

### 11.1.1 除法與取模操作

> 🟢 **Low Priority**：用移位操作取代昂貴的除法與取模。

整數除法和取模是**代價最高**的運算，當 `n` 是 2 的冪次時可用位元操作替代：

| 操作 | 替代方案（n 為 2 的冪） |
|------|----------------------|
| `i / n` | `i >> log2(n)` |
| `i % n` | `i & (n - 1)` |

> 若 `n` 是 literal 常數，編譯器會**自動轉換**。

---

### 11.1.2 迴圈計數器：有號 vs 無號整數

> 🟡 **Low Medium Priority**：迴圈計數器使用 `signed int`，非 `unsigned int`。

**理由**：
- C 標準中，`unsigned` 整數溢出語義明確定義 → 編譯器優化受限
- `signed` 整數溢出是未定義行為（UB）→ 編譯器可做更多優化

**範例**：
```c
// 不好：unsigned 限制編譯器優化 stride*i 的強度削減
for (unsigned i = 0; i < n; i++) {
    out[i] = in[offset + stride * i];
}

// 好：signed 允許更多編譯器優化
for (int i = 0; i < n; i++) {
    out[i] = in[offset + stride * i];
}
```

---

### 11.1.3 Reciprocal Square Root

**必須明確呼叫**：
- Single-precision：`rsqrtf(x)` ← 直接硬體指令
- Double-precision：`rsqrt(x)`

> 編譯器**不一定**會將 `1.0f / sqrtf(x)` 優化為 `rsqrtf(x)`（若此轉換違反 IEEE-754 語義則不會）。

---

### 11.1.4 避免 Double → Float 隱式轉換

> 🟢 **Low Priority**：避免 double 常數被自動轉換成 float。

**常見問題**：
- `double` 常數（無 `f` 後綴）用於 single-precision 計算 → 插入轉換指令
- `char`/`short` 操作數通常需先轉換為 `int`

**正確做法**：single-precision 常數一律加 `f` 後綴：
```c
// 錯誤：3.14159... 是 double 常數
float x = 3.14159265358979 * val;

// 正確
float x = 3.141592653589793f * val;  // 或 M_PI_F
```

---

### 11.1.5 小分數指數的加速公式

`pow(x, 1.0/3.0)` 比直接使用 `cbrt(x)` 慢且精度低，請用以下公式替代：

| 計算 | 建議公式 |
|------|---------|
| x^(1/9) | `r = rcbrt(rcbrt(x))` |
| x^(1/6) | `r = rcbrt(rsqrt(x))` |
| x^(1/4) | `r = rsqrt(rsqrt(x))` |
| x^(1/3) | `r = cbrt(x)` |
| x^(1/2) | `r = sqrt(x)` |
| x^(-1/2) | `r = rsqrt(x)` |
| x^(2/3) | `r = cbrt(x); r = r*r` |
| x^(3/4) | `r = sqrt(x); r = r*sqrt(r)` |
| x^(3/2) | `r = x*sqrt(x)` |
| x^(-3/2) | `r = (1/x)*rsqrt(x)` |

> 以上公式適用於 `x >= 0`（即 `signbit(x) == 0`）。

---

### 11.1.6 Math Library 選擇

> 💡 **Medium Priority**：當速度優先於精度時，使用快速 Math Library。

**兩類函式比較**：

| 命名規則 | 範例 | 特性 |
|---------|------|------|
| `__functionName()` | `__sinf()`, `__expf()` | 直接對應硬體，**快但精度較低** |
| `functionName()` | `sinf()`, `expf()` | 標準精度，較慢；引數規約需 local memory |

**效能差距**：`__sinf()` / `__cosf()` / `__expf()` 吞吐量遠高於不帶底線版本（後者可能慢 10×）。

#### sincos 組合優化

同時計算 sin 和 cos 時，使用 sincos 系列函式：
```c
__sincosf(x, &s, &c);   // 單精度快速版
sincosf(x, &s, &c);     // 單精度標準版
sincos(x, &s, &c);      // 雙精度
```

#### -use_fast_math 編譯選項

```bash
nvcc -use_fast_math ...
```

效果：
- 所有 `functionName()` → `__functionName()`
- 停用 single-precision denormal 支援
- 降低 single-precision 除法精度

> ⚠️ 這是激進優化，可能改變特殊值行為。建議**選擇性**使用快速版本，而非全域套用。

#### 其他效能提示

> 💡 **Medium Priority**：盡量使用更特化的數學函式。

| 建議 | 原因 |
|------|------|
| 小整數冪（x², x³）用明確乘法 | 比 `pow()` 快且避免 CSE 失效 |
| 底數 2 或 10 的指數 → `exp2f()` / `exp10f()` | 比 `powf()` 快最多 10× |
| x^(1/3) → `cbrtf(x)` | 比 `powf(x, 1.0f/3.0f)` 快且精確 |
| `sin(π*x)` → `sinpif(x)` | 更快（簡化引數規約）且更精確（使用無限精度的 π） |

---

### 11.1.7 精度相關編譯器選項

| 選項 | 效果 |
|------|------|
| `-ftz=true` | Denormal 數字 flush 為零 |
| `-prec-div=false` | 降低除法精度（換取速度） |
| `-prec-sqrt=false` | 降低 sqrt 精度（換取速度） |
| `-use_fast_math` | 以上全部 + `functionName()` → `__functionName()` |

---

## 11.2 Memory Instructions

> 🔴 **High Priority**：盡量減少 Global Memory 使用，優先使用 Shared Memory。

Global Memory 存取延遲為**數百個 clock cycles**：

```c
__shared__ float shared[32];
__device__ float device[32];
shared[threadIdx.x] = device[threadIdx.x];  // 高延遲 Global Memory 讀取
```

延遲可由 Thread Scheduler 透過執行其他獨立算術指令來隱藏，但最好的策略是**避免 Global Memory 存取**。

---

## 優先級總結

| 優先級 | 策略 |
|--------|------|
| 🔴 High | 最小化 Global Memory 存取 |
| 💡 Medium | 使用快速 Math Library（速度 > 精度時） |
| 💡 Medium | 使用更特化的數學函式（exp2f, sinpif 等） |
| 🟡 Low-Medium | 迴圈計數器用 signed int |
| 🟢 Low | 除法/取模改用位移/位元操作 |
| 🟢 Low | 避免 double → float 隱式轉換 |

## 相關章節

- [[CUDA-BestPractices-06-GettingRightAnswer]]：浮點精度與 IEEE 754
- [[CUDA-BestPractices-09-MemoryOptimizations]]：記憶體優化詳細策略
- [[CUDA-BestPractices-12-ControlFlow]]：控制流優化
