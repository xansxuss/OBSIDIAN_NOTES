---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/interval
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/interval/cuda_interval_lib.h, cuda_interval.h
author: NVIDIA
published:
created: 2026-12-11
description: 區間算術(interval arithmetic)在GPU上的C++模板實作，搭配區間牛頓法(Interval Newton Method)在裝置端用堆疊遞迴尋找函式所有根
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - IntervalArithmetic
  - NewtonMethod
  - Templates
---

# 2_Concepts_and_Techniques/interval 原始碼解析

> 檔案：`cuda_interval_lib.h`（區間算術的C++類別與運算子重載）＋ `cuda_interval.h`（區間牛頓法求根演算法）。**區間算術（Interval Arithmetic）**是一種用「數值範圍 `[下界, 上界]`」取代單一浮點數做運算的數學工具，每一步運算都保證結果區間必定包含真實答案——常用於數值方法中需要「保證正確性範圍」的場合，例如本範例示範的：在一個給定區間內，**保證找出函式的所有根（零點）**，而非只是找到其中一個。

## 一、interval_gpu 類別——用運算子重載表達區間算術規則

```cpp
template <class T>
class interval_gpu {
  T low, up;   // 下界、上界
 public:
  __device__ __host__ T const &lower() const { return low; }
  __device__ __host__ T const &upper() const { return up; }
};

// 區間加法：下界相加取向下捨入，上界相加取向上捨入
inline __device__ interval_gpu<T> operator+(interval_gpu<T> const &x, interval_gpu<T> const &y) {
  return interval_gpu<T>(rnd.add_down(x.lower(), y.lower()), rnd.add_up(x.upper(), y.upper()));
}
```
`interval_gpu<T>` 是一個標頭檔內定義、裝置端與host端都能使用的模板類別（`__device__ __host__` 雙重標記），內部只是簡單儲存一對上下界數值，但透過**運算子重載**（`operator+`、`operator-`、`operator*` 等），讓使用者能像操作一般浮點數一樣寫 `a + b`，背後卻自動套用正確的區間算術規則——特別注意加法時**下界用向下捨入（`add_down`）、上界用向上捨入（`add_up`）**，這種刻意的捨入方向控制（稱為「方向性捨入」）確保計算結果的區間，必定完整涵蓋真實數學答案可能落在的範圍，不會因為浮點數捨入誤差而「意外縮小」區間、漏掉真實答案。

## 二、區間牛頓法——用區間版本的牛頓迭代，保證找到「所有」根

```cpp
// 區間牛頓法核心步驟：
T x = median(ix);          // 取目前區間的中點
I iq = f(I(x), thread_id);  // 計算函式在中點的值（用區間包裝，得到一個小區間）
I id = fd(ix, thread_id);   // 計算函式導數在整個區間上的值域（區間）
part1 = intersect(I(x) - iq/id, ix);   // 牛頓法公式的區間版本：x - f(x)/f'(區間)，再與原區間取交集

if (should_bisect(ix, part1, part2, alpha)) {
  // 牛頓法這步收斂改善有限：退化成二分法，簡單地把區間切成兩半
  part1 = I(ix.lower(), x);
  part2 = I(x, ix.upper());
}
```
一般（單點）牛頓法 `x_{n+1} = x_n - f(x_n)/f'(x_n)` 只能找到「從某個起始點出發、收斂到的那一個根」，若函式在搜尋範圍內有多個根，傳統牛頓法無法保證找全。**區間牛頓法**把牛頓法公式中的導數項 `f'(x)` 換成「導數在整個區間上的值域」（一個區間而非單一數值），這樣算出來的新區間 `part1`（甚至可能因為除以一個跨越零的區間而分裂成 `part1`/`part2` 兩段）必定包含該子區間內的所有根；當牛頓法在某一步改善有限時（`should_bisect` 判斷），演算法會退化成最簡單可靠的**二分法**，直接把目前區間切成兩半繼續遞迴搜尋——這保證了演算法最終一定能窮舉找出原始區間內的所有根，不會因為牛頓法局部收斂的特性而漏掉任何一個。

## 三、裝置端堆疊——用迴圈（而非遞迴）在GPU上模擬「分支搜尋樹」

```cpp
template <class T, int THREADS, int DEPTH_RESULT>
__device__ void newton_interval_naive(global_stack<interval_gpu<T>, DEPTH_RESULT, THREADS> &result,
                                      interval_gpu<T> const &ix0, int thread_id) {
  local_stack<I, DEPTH_WORK> work;     // 裝置端手寫的堆疊資料結構，存放「待處理」的區間
  work.push(ix0);
  while (!work.empty()) {
    I ix = work.pop();
    if (is_minimal(ix, thread_id)) {
      result.push(ix);                // 區間已經窄到可視為一個根，存進結果堆疊
    } else {
      // ...計算part1/part2，視情況push回work堆疊，繼續處理...
    }
  }
}
```
由於每次分裂可能產生 0、1 或 2 個子區間，整個搜尋過程形成一棵不規則的分支樹——範例提供兩種實作：`newton_interval_naive` 用手寫的 `local_stack`（裝置端陣列模擬的堆疊）以**迴圈**方式處理，避免遞迴呼叫的額外負擔；`newton_interval_rec` 則直接用 **C++ 遞迴函式呼叫**實作（範例原始碼標註此版本僅能在 Compute Capability 2.0 以上執行，因為裝置端遞迴呼叫需要硬體支援的呼叫堆疊）。兩種版本提供了「手動管理堆疊換取效能可控性」與「直接利用語言遞迴特性換取程式碼簡潔」的經典取捨對照。

## 相關筆記

- [[CUDA125-SMP-0Intro-36-cpp11_cuda]]（CUDA裝置端對現代C++特性支援程度的另一個例證：本篇的模板類別與運算子重載，呼應該篇裝置端lambda/模板函式子的主題）
- [[CUDA125-SMP-0Intro-38-mergeSort]]（同屬「遞迴分裂問題成子問題」結構的演算法，可對照遞迴 vs 迭代實作的設計取捨）
