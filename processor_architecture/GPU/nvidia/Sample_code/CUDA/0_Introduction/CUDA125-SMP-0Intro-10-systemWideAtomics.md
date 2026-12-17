---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/systemWideAtomics
source: cuda-samples-12.5/Samples/0_Introduction/systemWideAtomics/systemWideAtomics.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範CUDA 8.0+的_system尾綴原子操作(atomicAdd_system等)，讓GPU kernel與CPU執行緒能對同一塊Unified Memory做跨裝置原子操作
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - AtomicOperations
  - UnifiedMemory
  - SystemWideAtomic
---

# 0_Introduction/systemWideAtomics 原始碼解析

> 檔案：`systemWideAtomics.cu`。示範 CUDA 8.0（Pascal 架構，Compute Capability ≥ 6.0）引入的 **`_system` 尾綴原子操作**——讓 GPU kernel 與 CPU 執行緒能**同時**對同一塊 Unified Memory 中的變數做原子操作，且彼此之間的原子性保證橫跨 CPU／GPU 兩種處理器（一般的 `atomicAdd()` 只保證在 GPU 內部的執行緒之間具原子性）。

## 一、前置條件檢查——硬體能力決定記憶體配置策略

```cuda
cudaGetDeviceProperties(&device_prop, dev_id);
if (!device_prop.managedMemory) { exit(EXIT_WAIVED); }       // 需支援 Unified Memory
if (device_prop.computeMode == cudaComputeModeProhibited) { exit(EXIT_WAIVED); }
if (device_prop.major < 6) { exit(EXIT_WAIVED); }             // 需 Compute Capability ≥ 6.0（Pascal起）

if (device_prop.pageableMemoryAccess) {
  atom_arr = (int *)malloc(sizeof(int) * numData);            // 裝置能直接存取一般malloc記憶體
} else {
  cudaMallocManaged(&atom_arr, sizeof(int) * numData);        // 退而求其次，用Unified Memory
}
```
`_system` 原子操作需要 Compute Capability 6.0（Pascal）以上硬體支援。更細緻的是 `device_prop.pageableMemoryAccess` 這個欄位：部分較新架構（如具備完整 Address Translation Service 的系統）讓 GPU 能**直接存取一般 `malloc()` 配置的可分頁記憶體**，完全不需要 `cudaMallocManaged`；若裝置不具備這項能力，才需要退而求其次改用 Unified Memory（`cudaMallocManaged`）讓 CPU 與 GPU 都能存取同一塊邏輯記憶體位址。

## 二、GPU 端——`_system` 尾綴函式家族

```cuda
__global__ void atomicKernel(int *atom_arr) {
  atomicAdd_system(&atom_arr[0], 10);
  atomicExch_system(&atom_arr[1], tid);
  atomicMax_system(&atom_arr[2], tid);
  atomicMin_system(&atom_arr[3], tid);
  atomicInc_system((unsigned int *)&atom_arr[4], 17);
  atomicDec_system((unsigned int *)&atom_arr[5], 137);
  atomicCAS_system(&atom_arr[6], tid - 1, tid);
  atomicAnd_system(&atom_arr[7], 2 * tid + 7);
  atomicOr_system(&atom_arr[8], 1 << tid);
  atomicXor_system(&atom_arr[9], tid);
}
```
每個標準 CUDA 原子函式（`atomicAdd`/`atomicExch`/`atomicMax`/`atomicMin`/`atomicInc`/`atomicDec`/`atomicCAS`/`atomicAnd`/`atomicOr`/`atomicXor`）都有對應的 `_system` 版本——差異純粹在**原子性保證的範圍**：一般版本只保證對同一個 GPU 內所有執行緒而言是原子的；`_system` 版本則保證對**整個系統**（這張 GPU 上的所有執行緒 **加上** CPU 上所有執行緒）而言都是原子的。對應地還有 `_block` 尾綴（範圍縮小到只保證同一個執行緒區塊內原子），三者形成由窄到寬的範圍層級：`_block` < 預設（GPU-wide） < `_system`。

## 三、CPU 端——用 GCC/Clang 內建原子函式做對照組

```c
void atomicKernel_CPU(int *atom_arr, int no_of_threads) {
  for (...) {
    __sync_fetch_and_add(&atom_arr[0], 10);               // 對應 atomicAdd_system
    __sync_lock_test_and_set(&atom_arr[1], i);             // 對應 atomicExch_system
    // atomicMax/Min 沒有直接對應的 GCC built-in，用 compare-and-swap 迴圈手刻：
    do {
      expected = atom_arr[2];
      old = __sync_val_compare_and_swap(&atom_arr[2], expected, max(expected, i));
    } while (old != expected);
    ...
  }
}
```
CPU 端用 GCC/Clang 的 `__sync_*` 內建原子函式（編譯器層級的原子操作原語，底層對應 x86 的 `LOCK` 前綴指令或 ARM 的 LDXR/STXR）執行**同一組邏輯運算**，操作**同一塊記憶體**（`atom_arr`，與 GPU kernel 操作的是完全相同的位址）。值得注意的是 `atomicMax`/`atomicMin` 沒有對應的單一 GCC built-in 指令，因此用 **CAS（compare-and-swap）迴圈**手動組出「若目前值仍是我讀到的那個，才嘗試寫入新值，否則重讀再試一次」的樂觀鎖（optimistic locking）模式——這是在缺乏硬體原生支援某種原子運算時，用 CAS 原語組合出任意原子操作的通用手法。

## 四、main() 中——GPU kernel 與 CPU 函式同時對同一塊記憶體操作

```cuda
atomicKernel<<<numBlocks, numThreads>>>(atom_arr);  // 非阻塞發派，GPU開始跑
atomicKernel_CPU(atom_arr, numBlocks * numThreads); // CPU緊接著也開始跑，同一個atom_arr
cudaDeviceSynchronize();                             // 等GPU做完
```
kernel 啟動本身是非同步的，所以這兩行程式碼實際上造成 **GPU 與 CPU 同時在對同一塊 `atom_arr` 做原子操作**——若沒有 `_system` 這組保證跨裝置原子性的函式，CPU 與 GPU 各自的寫入可能互相覆蓋、產生競爭條件（race condition）導致結果錯誤；`verify()` 函式最終驗證總和、最大/最小值、AND/OR/XOR 的位元結果是否與「`2 × numBlocks × numThreads` 個執行緒都正確貢獻一次」的理論值相符，間接驗證了跨裝置原子性確實生效。

## 相關筆記

- [[CUDA125-SMP-0Intro-06-simpleZeroCopy]]（Unified Memory／Mapped Memory 概念的對照）
