---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/particles
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/particles/particles_kernel_impl.cuh, particleSystem_cuda.cu
author: NVIDIA
published:
created: 2026-12-11
description: 大量粒子碰撞模擬的均勻網格(uniform grid)空間劃分管線，calcHash+thrust排序+reorderDataAndFindCellStart三階段把O(n²)碰撞檢測降為O(n)
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ParticleSystem
  - UniformGrid
  - Thrust
  - SpatialPartitioning
---

# 2_Concepts_and_Techniques/particles 原始碼解析

> 檔案：`particles_kernel_impl.cuh`（核心kernel）＋ `particleSystem_cuda.cu`（host端排序呼叫）。本範例模擬大量粒子（可達數萬到數十萬顆）之間的物理碰撞——若直接用「每顆粒子檢查與所有其他粒子的距離」的樸素做法，複雜度是 `O(n²)`，粒子數一多立刻無法負擔。範例示範如何用**均勻網格（Uniform Grid）空間劃分**，把碰撞檢測複雜度降到接近 `O(n)`，是空間資料結構在 GPU 平行運算中的經典應用。

## 一、問題核心——只需要檢查「鄰近」的粒子，不需要檢查全部

均勻網格的想法很單純：把整個模擬空間切割成許多相同大小的立方體格子（cell），每顆粒子依其座標被歸類到某一格；兩顆粒子若要碰撞，必定位於同一格或相鄰格——因此每顆粒子只需要檢查「自己所在格與周圍 26 個相鄰格（3×3×3）」內的其他粒子，而非檢查全部粒子。問題在於：如何讓 GPU 快速找出「某個格子內有哪些粒子」？範例用三階段管線解決。

## 二、第一階段：calcHashD——為每顆粒子計算所屬格子的雜湊值

```cuda
__global__ void calcHashD(uint *gridParticleHash, uint *gridParticleIndex, float4 *pos, uint numParticles) {
  uint index = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
  float4 p = pos[index];
  int3 gridPos = calcGridPos(make_float3(p.x, p.y, p.z));   // 座標 → 格子的三維索引(gx,gy,gz)
  uint hash = calcGridHash(gridPos);                          // 三維索引 → 一維雜湊值(方便排序)
  gridParticleHash[index] = hash;      // 記錄這顆粒子屬於哪個格子
  gridParticleIndex[index] = index;    // 記錄這顆粒子原本的索引編號
}
```
每個執行緒負責一顆粒子，依其目前位置算出所屬格子的三維索引，再轉換成一維雜湊值——這一步把「空間位置」問題轉換成「可排序的數值」問題，為下一步鋪路。

## 三、第二階段：thrust::sort_by_key——依格子雜湊值排序，讓同一格的粒子在記憶體中相鄰

```cpp
void sortParticles(uint *dGridParticleHash, uint *dGridParticleIndex, uint numParticles) {
  thrust::sort_by_key(
      thrust::device_ptr<uint>(dGridParticleHash),
      thrust::device_ptr<uint>(dGridParticleHash + numParticles),
      thrust::device_ptr<uint>(dGridParticleIndex));   // key排序，value(粒子索引)跟著一起重排
}
```
直接呼叫 **Thrust** 函式庫的 `sort_by_key()`，以剛剛算出的格子雜湊值為鍵（key）排序，粒子索引（value）跟著鍵一起重新排列——排序完成後，**屬於同一個格子的粒子，在這份排序後的陣列中會彼此相鄰**，這是整個演算法效率的關鍵：只要知道某個格子在排序後陣列中的「起始位置」與「結束位置」，就能用一個簡單的連續範圍走訪，存取該格子內的所有粒子。這與 [[CUDA125-SMP-0Intro-36-cpp11_cuda]] 筆記提到的「善用現成函式庫 vs 手寫實作」的取捨一致——這裡直接借助 Thrust 高度最佳化的平行排序，不需要自己實作排序演算法。

## 四、第三階段：reorderDataAndFindCellStartD——找出每個格子在排序陣列中的起訖位置

```cuda
__global__ void reorderDataAndFindCellStartD(uint *cellStart, uint *cellEnd, ...) {
  // 利用shared memory快取相鄰執行緒的雜湊值，偵測雜湊值「從上一個值變成新值」的邊界
  if (index == 0 || hash != sharedHash[threadIdx.x]) {
    cellStart[hash] = index;                              // 這個格子的粒子從這個位置開始
    if (index > 0) cellEnd[sharedHash[threadIdx.x]] = index;  // 前一個格子到這裡結束
  }
  if (index == numParticles - 1) cellEnd[hash] = index + 1;
}
```
排序完成後，程式需要知道「格子 X 的粒子資料從排序陣列的哪個位置開始、哪個位置結束」——這個 kernel 讓每個執行緒比對自己與前一個執行緒的格子雜湊值，只要雜湊值發生變化，就代表這是一個新格子的起點（同時也是前一個格子的終點），記錄進 `cellStart[]`/`cellEnd[]` 陣列。

## 五、碰撞檢測——只走訪 3×3×3 鄰近格子

```cuda
__device__ float3 collideCell(int3 gridPos, uint index, float3 pos, float3 vel, float4 *oldPos, float4 *oldVel,
                              uint *cellStart, uint *cellEnd) {
  uint startIndex = cellStart[gridHash];
  if (startIndex != 0xffffffff) {
    uint endIndex = cellEnd[gridHash];
    for (uint j = startIndex; j < endIndex; j++) {   // 只走訪這一格內的粒子（範圍已知，O(1)查找）
      force += collideSpheres(pos, pos2, vel, vel2, ...);
    }
  }
}
// collideD()外層迴圈遍歷3x3x3=27個鄰近格子，各自呼叫collideCell
```
有了 `cellStart[]`/`cellEnd[]`，每顆粒子只需要遍歷自己與周圍 27 個格子（3×3×3），對每個格子用 `cellStart`/`cellEnd` 查出範圍並走訪該範圍內的粒子做碰撞檢測——整個流程把原本 `O(n²)` 的全對全比較，轉換成「排序 `O(n log n)` + 碰撞檢測近似 `O(n)`」（假設粒子分布大致均勻，每格粒子數量大致固定）的做法，是空間資料結構加速碰撞檢測的經典範例。

## 相關筆記

- [[CUDA125-SMP-0Intro-38-mergeSort]]（另一個善用排序達成演算法最佳化的範例，可對照自行實作排序vs呼叫Thrust函式庫的取捨）
- [[CUDA125-SMP-2Concepts-10-imageDenoising]]（同屬「利用資料局部性加速」主題，但本篇是空間資料結構層級的局部性，而非shared memory層級）
