---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAtomicIntrinsics
source: cuda-samples-12.5/Samples/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics_kernel.cuh
author: NVIDIA
published:
created: 2026-12-11
description: 完整列舉CUDA裝置端基礎原子函式家族(算術/位元/CAS)，各執行緒同時安全更新同一記憶體位址的read-modify-write原語
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - AtomicOperations
  - RaceCondition
---

# 0_Introduction/simpleAtomicIntrinsics 原始碼解析

> 檔案：`simpleAtomicIntrinsics_kernel.cuh`。與 [[CUDA125-SMP-0Intro-10-systemWideAtomics]] 不同——該篇關注的是「作用範圍（scope）」（`_system` 跨CPU/GPU、預設GPU-wide、`_block` 區塊內），本篇則是**基礎原子函式家族本身**的完整列舉與語意說明，是理解任何原子操作之前該先掌握的基礎字彙表。

## 一、為什麼需要原子操作——競爭條件（race condition）

當**多個執行緒同時**對**同一個記憶體位址**做「讀取→修改→寫回」（read-modify-write）時，若不加任何保護，各執行緒的讀寫步驟可能交錯執行，導致某些更新被覆蓋、遺失——這就是競爭條件。原子操作（atomic operation）保證整個「讀取→修改→寫回」動作由硬體層級**不可分割地**完成，其他執行緒的同類操作必須排隊依序執行，不會互相干擾，是在不使用鎖（lock）或 `__syncthreads()` 的前提下，安全地讓多執行緒共同更新同一筆資料的手段。

## 二、算術類原子函式

```cuda
atomicAdd(&g_odata[0], 10);              // 讀出舊值，加10，寫回；回傳「加之前」的舊值
atomicSub(&g_odata[1], 10);              // 減法版本
atomicExch(&g_odata[2], tid);            // 無條件交換：寫入新值，回傳舊值
atomicMax(&g_odata[3], tid);             // 寫回「舊值與tid兩者中較大者」
atomicMin(&g_odata[4], tid);             // 寫回「舊值與tid兩者中較小者」
atomicInc((unsigned int *)&g_odata[5], 17);  // 類似計數器遞增，但到達17後歸零迴繞
atomicDec((unsigned int *)&g_odata[6], 137); // 計數器遞減，但為0或超過137時歸137
```
這些函式全部回傳**操作之前的舊值**（除了語意本來就是回傳新舊值比較結果的 `atomicMax`/`atomicMin` 本身即為新值），方便呼叫端需要時取得更新前的狀態。`atomicInc`／`atomicDec` 是刻意為「有界計數器」設計的特化版本：`atomicInc(addr, val)` 的語意是「若舊值 < val，遞增；否則歸零」，`atomicDec` 則相反，常用於實作環狀緩衝區（ring buffer）的讀寫索引。

## 三、位元類與比較交換（CAS）原子函式

```cuda
atomicAnd(&g_odata[8], 2 * tid + 7);   // 位元AND
atomicOr(&g_odata[9], 1 << tid);      // 位元OR——每個執行緒點亮自己對應的那一個bit
atomicXor(&g_odata[10], tid);          // 位元XOR

atomicCAS(&g_odata[7], tid - 1, tid);  // Compare-And-Swap：若目前值==tid-1，才寫入tid；回傳(無論是否寫入)的舊值
```
`atomicOr` 搭配 `1 << tid` 是很常見的「多執行緒各自回報自己是否存在/完成」寫法——每個執行緒把自己專屬的那一個位元設為1，最後讀出的整數值就是一個位元遮罩（bitmask），直接反映哪些執行緒執行過這行程式碼。`atomicCAS`（Compare-And-Swap）是所有原子操作中**最通用、最底層**的一個——事實上，其餘所有原子函式（`atomicAdd`/`atomicMax`/...）在不支援該操作的硬體上，都可以用一個 `atomicCAS` 包裝的重試迴圈（compare-and-swap loop，見 [[CUDA125-SMP-0Intro-10-systemWideAtomics]] 中 CPU 端用 GCC `__sync_*` 內建函式實作 max/min 的例子）手動合成出來：「讀出目前值 → 計算出想要的新值 → 用 CAS 嘗試寫入，若其間已被別人改過就重讀重算再試一次」，是理解其他所有原子操作底層原理的基石。

## 四、host 端對照驗證

本範例的 `simpleAtomicIntrinsics_cpu.cpp` 提供一份 CPU 端的序列實作，計算出每個原子操作「如果沒有競爭地依序執行」應該得到的正確答案，再與 GPU 端眾多執行緒同時執行原子操作後的實際結果比對——是 [[CUDA125-SMP-0Intro-24-cppIntegration]] 中介紹過的 gold reference 驗證模式的又一次應用，在這裡特別關鍵：如果 kernel 不小心漏用了某個原子函式、改用一般的非原子讀寫，GPU 版本的結果會因競爭條件而與 CPU 版本不一致，藉此驗證能快速抓出這類錯誤。

## 相關筆記

- [[CUDA125-SMP-0Intro-10-systemWideAtomics]]（原子操作的作用範圍：_system/預設/_block）
- [[CUDA125-SMP-0Intro-24-cppIntegration]]（CPU gold reference 驗證模式）
