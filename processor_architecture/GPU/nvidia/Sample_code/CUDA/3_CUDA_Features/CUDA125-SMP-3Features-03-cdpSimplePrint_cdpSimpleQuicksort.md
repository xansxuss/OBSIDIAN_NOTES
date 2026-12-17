---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/cdpSimplePrint + cdpSimpleQuicksort
source: cuda-samples-12.5/Samples/3_CUDA_Features/cdpSimplePrint/, cdpSimpleQuicksort/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA Dynamic Parallelism(CDP)基礎入門——kernel內直接遞迴啟動子kernel，示範樹狀遞迴列印與GPU端遞迴quicksort
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DynamicParallelism
  - CDP
  - Quicksort
  - Recursion
---

# 3_CUDA_Features/cdpSimplePrint + cdpSimpleQuicksort 原始碼解析

> 這兩篇是 **CUDA Dynamic Parallelism（CDP，動態平行化）** 系列範例的入門篇，需要 Compute Capability 3.5 以上裝置。CDP 允許 GPU 上執行中的 kernel **直接從裝置端啟動新的子 kernel**，不需要先回到 host（CPU）再重新啟動——這讓具有遞迴或不規則平行結構的演算法（如樹狀搜尋、自適應細分、分治排序）能完全在 GPU 上自行展開，不必每一層遞迴都付出一次 host-device 往返的開銷。

## 一、cdpSimplePrint——最簡單的裝置端遞迴啟動

```cuda
__global__ void cdp_kernel(int max_depth, int depth, int thread, int parent_uid) {
  __shared__ int s_uid;
  if (threadIdx.x == 0) {
    s_uid = atomicAdd(&g_uids, 1);    // 每個block產生一個獨一無二的ID
  }
  __syncthreads();
  print_info(depth, thread, s_uid, parent_uid);   // 印出自己的深度、父區塊ID等資訊

  if (++depth >= max_depth) {
    return;    // 達到最大深度就停止遞迴
  }
  cdp_kernel<<<gridDim.x, blockDim.x>>>(max_depth, depth, threadIdx.x, s_uid);  // 關鍵：kernel內部直接啟動下一層kernel
}
```
`cdp_kernel<<<...>>>()` 這一行**在 kernel 函式本體內部**出現——這正是 Dynamic Parallelism 的核心語法：一個正在 GPU 上執行的 kernel，可以像 host 端程式碼一樣，用同樣的 `<<<...>>>` 語法直接啟動另一個子 kernel，完全不需要回到 CPU。本範例用這個機制遞迴地啟動下一層，每一層的區塊數維持跟上一層相同，直到達到 `max_depth`，印出一棵清楚呈現「父區塊→子區塊」階層關係的樹狀啟動紀錄，直觀展示 CDP 遞迴展開的行為模式。

## 二、cdpSimpleQuicksort——分治演算法的自然GPU實作

```cuda
__global__ void cdp_simple_quicksort(unsigned int *data, int left, int right, int depth) {
  if (depth >= MAX_DEPTH || right - left <= INSERTION_SORT) {
    selection_sort(data, left, right);   // 資料量夠小或遞迴太深時改用簡單排序法，避免遞迴無限展開
    return;
  }
  // ...用pivot把data[left..right]分割成兩半（標準quicksort partition邏輯）...
  int nright = rptr - data, nleft = lptr - data;

  if (left < (rptr - data)) {
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cdp_simple_quicksort<<<1, 1, 0, s>>>(data, left, nright, depth + 1);   // 遞迴處理左半部，用獨立stream讓兩半能平行執行
    cudaStreamDestroy(s);
  }
  if ((lptr - data) < right) {
    cudaStream_t s1;
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    cdp_simple_quicksort<<<1, 1, 0, s1>>>(data, nleft, right, depth + 1);  // 遞迴處理右半部
    cudaStreamDestroy(s1);
  }
}
```
Quicksort 是典型的分治（divide-and-conquer）演算法：每次呼叫把資料切成左右兩半，再各自遞迴排序。在沒有 CDP 的世界裡，要在 GPU 上實作這種遞迴結構非常笨拙（通常得手動維護一個堆疊陣列來模擬遞迴，或是每切一層就回到 host 重新啟動 kernel）；有了 CDP，`cdp_simple_quicksort` 可以**用跟一般遞迴函式幾乎一模一樣的寫法**，直接在 kernel 內呼叫自己（啟動一個新的子 kernel 執行個體）處理切分後的左右兩半——每次遞迴呼叫都搭配一個獨立建立的 `cudaStreamNonBlocking` stream，讓左右兩半的子 kernel 能夠平行、互不阻塞地被 GPU 排程器安排執行，而不是依序串行執行；當資料量小到一定程度（`INSERTION_SORT` 閾值）或遞迴深度達到上限（`MAX_DEPTH`，避免因資料極端不平衡導致遞迴過深甚至耗盡裝置端的執行環境資源）時，改用簡單排序法結束遞迴。

## CDP 使用上的關鍵考量（兩篇範例共通）

- **裝置端啟動也要付出啟動開銷**：雖然免去了 host-device 往返，子 kernel 的啟動仍然有其成本，過度細碎的遞迴（例如像 quicksort 一樣切到剩 1 個元素才停止）反而可能比平坦化的平行演算法慢，這也是為何兩篇範例都設有遞迴深度上限或改用簡單排序法的門檻。
- **裝置端 stream 與同步**：裝置端啟動的子 kernel 與父 kernel 之間是非同步的（父 kernel 啟動完子 kernel 後可以繼續執行，不會自動等待子 kernel 完成），若需要等待子 kernel 完成才能繼續，必須用裝置端版本的同步機制（如 `cudaDeviceSynchronize()` 的裝置端呼叫）。
- **這類演算法若用純平坦化平行手法改寫會困難得多**：樹狀展開的 cdpSimplePrint、不規則切分的 quicksort，都是「問題規模與平行工作量在執行期才能確定」的典型例子——CDP 的價值正在於讓這類不規則平行結構能用接近一般遞迴函式的直覺寫法在 GPU 上實作，而非被迫先設計出複雜的扁平化等價演算法。

## 相關筆記

- [[CUDA125-SMP-2Concepts-15-SortScan]]（sortingNetworks的資料無關排序網路，與本篇quicksort的資料相依分治法形成對照）
- [[CUDA125-SMP-0Intro-38-mergeSort]]（另一種分治排序，在GPU上用扁平化方式手動管理遞迴層級，與本篇CDP直接遞迴的寫法形成鮮明對比）
