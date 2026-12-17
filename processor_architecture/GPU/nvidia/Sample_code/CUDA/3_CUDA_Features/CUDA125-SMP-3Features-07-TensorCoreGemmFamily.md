---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/cudaTensorCoreGemm + bf16TensorCoreGemm + tf32TensorCoreGemm + immaTensorCoreGemm + dmmaTensorCoreGemm
source: cuda-samples-12.5/Samples/3_CUDA_Features/cudaTensorCoreGemm/, bf16TensorCoreGemm/, tf32TensorCoreGemm/, immaTensorCoreGemm/, dmmaTensorCoreGemm/
author: NVIDIA
published:
created: 2026-12-11
description: WMMA API驅動Tensor Core做矩陣乘加運算(GEMM)，涵蓋half/bf16/tf32/int8/double五種精度，並展示cuda::pipeline與Cooperative Groups的非同步記憶體拷貝
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - TensorCore
  - WMMA
  - GEMM
  - MixedPrecision
  - AsyncCopy
---

# 3_CUDA_Features/TensorCoreGemm 系列範例解析（cudaTensorCoreGemm + bf16/tf32/imma/dmma 四個變體）

> 這五篇範例共用同一套核心機制——**WMMA（Warp Matrix Multiply and Accumulate）API**，操作 GPU 的 **Tensor Core** 硬體單元執行矩陣乘加運算（GEMM: D = A×B + C）。差異在於使用的資料精度（half/bf16/tf32/int8/double）以及搭配的進階技巧（非同步記憶體拷貝、擴充共享記憶體），因此合併成一篇筆記，以 WMMA 共通概念為主軸，再逐一說明各變體的獨特之處。

## 一、WMMA API 共通模式——以warp為單位操作矩陣「片段（fragment）」

```cuda
// 宣告矩陣片段：每個片段代表一個warp（32個執行緒合作）共同持有的一小塊矩陣資料
wmma::fragment<wmma::matrix_a, M, N, K, half, wmma::row_major> a[WARP_ROW_TILES];
wmma::fragment<wmma::matrix_b, M, N, K, half, wmma::col_major> b[WARP_COL_TILES];
wmma::fragment<wmma::accumulator, M, N, K, float> c[WARP_COL_TILES][WARP_ROW_TILES];

wmma::load_matrix_sync(a[i], tile_ptr, K * CHUNK_K + SKEW_HALF);   // 整個warp合作把一塊矩陣資料從共享記憶體載入fragment
wmma::load_matrix_sync(b[j], tile_ptr, K * CHUNK_K + SKEW_HALF);
wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);                      // 關鍵：呼叫Tensor Core硬體執行矩陣乘加（D=A*B+C）
wmma::store_matrix_sync(tile_ptr, c[i][j], SHMEM_STRIDE, C_LAYOUT); // 把累加結果寫回共享記憶體
```
`wmma::fragment` 是一種特殊的資料容器——它不是由單一執行緒持有的普通變數，而是代表「一個 warp（32 個執行緒）**合作**持有的一小塊矩陣資料」，實際上每個執行緒只保存片段中的一部分元素，底層的分佈細節由 API 隱藏管理。`wmma::load_matrix_sync()` 需要整個 warp 一起呼叫才能正確把矩陣資料載入片段；`wmma::mma_sync()` 是整組 API 的核心——它直接呼叫 GPU 的 **Tensor Core** 硬體單元（一種專門為矩陣乘加運算設計的專用電路，吞吐量遠高於一般 CUDA Core 逐元素計算），一次完成一個小矩陣區塊的乘加運算（`D = A×B + C`）；`wmma::store_matrix_sync()` 再把累加結果寫回記憶體。這套「warp 合作持有片段、呼叫同步 API 操作片段、底層交給 Tensor Core 硬體執行」的模式，是五篇範例共通的程式設計骨架，差異只在於 fragment 宣告中指定的資料型別（`half`/`__nv_bfloat16`/`tf32`/`int8`/`double`）。

## 二、各精度變體的差異與各自要解決的問題

| 範例 | 資料精度 | 累加精度 | 主要特色 |
|---|---|---|---|
| cudaTensorCoreGemm | half（FP16，e5m10） | float | 最基礎的WMMA GEMM範例，Volta世代Tensor Core入門 |
| bf16TensorCoreGemm | `__nv_bfloat16`（e8m7） | float | Ampere世代新增精度；bfloat16犧牲尾數精度換取與FP32相同的指數範圍，訓練深度學習模型時較不易發生數值溢位 |
| tf32TensorCoreGemm | tf32（e8m10，19-bit） | float | Ampere世代新增的「張量浮點32」格式，指數範圍與FP32相同但尾數精度介於FP16與FP32之間，讓既有FP32訓練程式碼幾乎不用改就能享受Tensor Core加速 |
| immaTensorCoreGemm | int8整數 | int32 | Volta世代新增的整數矩陣乘法，用於量化後的推論（inference）場景，吞吐量比浮點更高 |
| dmmaTensorCoreGemm | double（FP64雙精度） | double | Ampere世代新增，讓需要高精度的科學計算/數值模擬也能利用Tensor Core加速 |

**bf16 與 tf32 的對照**特別值得注意：兩者都是 Ampere 引入、都犧牲了部分 FP32 的精度去換取 Tensor Core 加速，但取捨方向不同——tf32 保留與 FP16 相近的尾數精度但換成 FP32 等級的指數範圍（19 bit vs FP16 的 16 bit），讓它成為「幾乎零程式碼修改即可加速既有 FP32 程式」的折衷選擇；bf16 則是更激進地犧牲尾數精度（只有 7 bit，比 FP16 的 10 bit 更少）換取與 FP32 完全相同的指數範圍，犧牲數值精確度但換取極佳的數值穩定性，是深度學習訓練場景偏好的格式。

## 三、非同步記憶體拷貝——用cuda::pipeline與Cooperative Groups隱藏資料搬運延遲

```cuda
// bf16TensorCoreGemm / tf32TensorCoreGemm / dmmaTensorCoreGemm 共通技巧
#include <cuda/pipeline>
cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
cuda::memcpy_async(&shmem_warp_stream_ptr[...], global_ptr, shape, pipe);   // 發起非同步拷貝，不阻塞執行緒
cuda::pipeline_consumer_wait_prior<0>(pipe);                                 // 需要資料時才真正等待這次拷貝完成

// dmmaTensorCoreGemm 額外示範Cooperative Groups版本的非同步拷貝
auto tile32 = cg::tiled_partition<32>(cta);
cg::memcpy_async(tile32, dst_ptr, src_ptr, cuda::aligned_size_t<alignof(double2)>{...});  // 以一個warp tile為單位合作搬運
cg::wait(cta);
```
從全域記憶體把下一輪要用的矩陣資料搬進共享記憶體，傳統做法是讓每個執行緒各自讀取再寫入共享記憶體（經過暫存器中轉），這段過程會阻塞執行緒直到搬運完成。`cuda::memcpy_async()`（CUDA 11 引入的 pipeline 介面）讓這個搬運動作變成**非同步**：發起拷貝後執行緒可以繼續做其他工作（例如對上一輪已經在共享記憶體裡的資料進行 `mma_sync` 運算），直到真正需要這批新資料時，才呼叫 `pipeline_consumer_wait_prior<0>()` 等待它完成——這讓「搬運下一批資料」與「計算目前這批資料」兩件事能夠重疊執行，隱藏記憶體延遲，同時相較傳統手法能省下中間暫存器的使用，降低暫存器壓力（register pressure）。`dmmaTensorCoreGemm` 進一步示範了 `cg::memcpy_async()`——用 Cooperative Groups 的介面達成同樣效果，但是以「一整個 tile（如一個 warp）合作搬運一塊資料」為單位，而非單一執行緒各自發起拷貝，這是 Cooperative Groups 對非同步拷貝這項技巧的進一步封裝。

## 四、immaTensorCoreGemm——擴充共享記憶體上限

```cuda
cudaFuncSetAttribute(compute_gemm_imma, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedMemSize);
```
int8 整數 GEMM 為了達到最佳效能，每個區塊需要用到的共享記憶體量，可能超過裝置預設允許單一 kernel 使用的共享記憶體上限（這個預設上限是歷史因素造成的保守值，實際硬體往往能提供更多）。`cudaFuncAttributeMaxDynamicSharedMemorySize` 這個 kernel 屬性，讓程式能明確向驅動程式「申請」提高某個特定 kernel 可用的動態共享記憶體上限，使 kernel 得以動態配置（`extern __shared__`）超過預設值的共享記憶體——這是一個與精度無關、但本系列中只有這篇特別需要用到的實務技巧。

## 相關筆記

- [[CUDA125-SMP-2Concepts-07-dct8x8]]（分離式演算法的計算模式，與Tensor Core的分塊矩陣乘法在「把大問題拆成小區塊，各自用硬體專用單元加速」的設計哲學上有相通之處）
- [[CUDA125-SMP-2Concepts-14-reduction]]（warp層級合作運算的基礎模式，WMMA fragment的「整個warp合作持有/操作一份資料」概念是其進階延伸）
