---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleVoteIntrinsics
source: cuda-samples-12.5/Samples/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh
author: NVIDIA
published:
created: 2026-12-11
description: 示範warp層級投票指令__any_sync/__all_sync，讓整個warp的執行緒依「是否有任何/全部成立」做出一致判斷
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - VoteIntrinsics
  - WarpLevelPrimitive
---

# 0_Introduction/simpleVoteIntrinsics 原始碼解析

> 檔案：`simpleVote_kernel.cuh`。示範 **Warp 層級投票指令（vote intrinsics）**——`__any_sync()`／`__all_sync()`，讓同一個 warp（32 個執行緒的 SIMT 執行單位）內的所有執行緒，針對「某個條件是否成立」做一次硬體層級的快速彙總，彙總結果會廣播回 warp 內每一個執行緒。與 [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]] 同屬裝置端基礎 intrinsic 指令家族，但原子操作解決的是「多執行緒安全更新同一筆資料」，投票指令解決的是「warp 內執行緒之間快速交換/彙總一個布林判斷」，兩者互補、場景不同。

## 一、__any_sync——「warp 內只要有任何一個成立」

```cuda
__global__ void VoteAnyKernel1(unsigned int *input, unsigned int *result, int size) {
  int tx = threadIdx.x;
  int mask = 0xffffffff;                    // 參與投票的執行緒遮罩：全部32個通道都參與
  result[tx] = __any_sync(mask, input[tx]);  // 只要warp內有任一執行緒的input[tx]非0，所有執行緒都得到非0
}
```
`__any_sync(mask, predicate)` 的語意：只要 `mask` 指定的這些通道（lane）中，**有任何一個**執行緒的 `predicate` 為真（非0），這個函式呼叫對 `mask` 中**每一個**執行緒都回傳真——也就是說，warp 內的 32 個執行緒原本可能各自算出不同的局部判斷結果，呼叫完 `__any_sync` 之後，**全部執行緒看到的都是同一個「至少有一個人成立」的彙總答案**，不需要透過 shared memory 或額外的同步步驟交換資訊。

## 二、__all_sync——「warp 內必須全部成立」

```cuda
__global__ void VoteAllKernel2(unsigned int *input, unsigned int *result, int size) {
  int tx = threadIdx.x;
  int mask = 0xffffffff;
  result[tx] = __all_sync(mask, input[tx]);  // 只有warp內「每一個」執行緒的input[tx]都非0，才全部回傳非0
}
```
`__all_sync(mask, predicate)` 則要求 `mask` 指定的所有執行緒的 `predicate` **全部**為真，結果才為真；只要有任何一個執行緒不滿足條件，整個 warp 得到的結果都是假。

## 三、`_sync` 後綴與 mask 參數——Volta 起的硬體語意

這兩個函式名稱都帶有 `_sync` 後綴（取代早期不帶 `_sync` 的舊版 `__any()`/`__all()`，在較新的 CUDA 版本中已棄用），並且需要明確傳入一個 `mask` 參數（`unsigned int`，32 個位元各自代表 warp 中的一個通道是否參與這次投票）——這是 Volta 架構引入**獨立執行緒排程（Independent Thread Scheduling）**後的必要調整：在此之前，硬體假設同一個 warp 內的 32 個執行緒永遠同步步進（lockstep），但 Volta 起允許 warp 內的執行緒各自獨立地分支、各自前進，因此任何「warp 層級」的指令都必須明確指定「這次操作究竟是哪些通道在參與」，而不能再依賴「大家反正都在同一行」這個不再成立的假設。本範例固定使用 `0xffffffff`（代表 32 個通道全部參與），對應的是最單純、所有執行緒都確實執行到這行程式碼的情境；若程式中有分支導致 warp 內只有部分執行緒會執行到投票指令，則必須傳入精確反映「實際還活著、會執行到這行」的通道遮罩，否則結果未定義。

## 四、跨 warp 的分組測試——VoteAnyKernel3

```cuda
__global__ void VoteAnyKernel3(bool *info, int warp_size) {
  int tx = threadIdx.x;
  unsigned int mask = 0xffffffff;
  bool *offs = info + (tx * 3);
  // 第2、3個warp的執行緒：此條件為真
  *offs = __any_sync(mask, (tx >= (warp_size * 3) / 2));
  *(offs + 1) = (tx >= (warp_size * 3) / 2 ? true : false);
  // 只有第3個warp「全部」執行緒都滿足，才設為true
  if (__all_sync(mask, (tx >= (warp_size * 3) / 2))) {
    *(offs + 2) = true;
  }
}
```
這個 kernel 刻意設計了跨越 1.5 個 warp 邊界的判斷條件（`warp_size * 3 / 2`），用來驗證投票指令**只在同一個 warp 內部**彙總——不同 warp 之間彼此獨立，不會互相影響彼此的投票結果；host 端把每個執行緒各自算出的「投票結果」與「單純的條件判斷結果」逐一比對，驗證投票指令的彙總範圍確實以 32 個執行緒為界，不會跨越到相鄰的 warp。

## 相關筆記

- [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]]（另一類裝置端基礎 intrinsic：原子讀改寫操作）
- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（`tile32.shfl_down` 等 warp 層級 shuffle 操作，與投票指令同屬 warp-level primitive 家族）
