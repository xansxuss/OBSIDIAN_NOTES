---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/cdpAdvancedQuicksort + cdpBezierTessellation + cdpQuadtree
source: cuda-samples-12.5/Samples/3_CUDA_Features/cdpAdvancedQuicksort/, cdpBezierTessellation/, cdpQuadtree/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA Dynamic Parallelism進階應用——warp層級atomics佇列式quicksort、依曲率自適應細分貝茲曲線、四元樹依點數動態遞迴切分空間
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DynamicParallelism
  - CDP
  - Quadtree
  - BezierCurve
  - AdaptiveTessellation
---

# 3_CUDA_Features/cdpAdvancedQuicksort + cdpBezierTessellation + cdpQuadtree 原始碼解析

> 延續 [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]] 介紹的 CDP（CUDA Dynamic Parallelism）基礎，這三篇展示 CDP 在**真實工作負載不均勻、必須依資料內容決定平行結構**的場景中的進階應用：每種情境都是「只有在 GPU 上實際算過資料後，才知道接下來該展開多少平行工作」，這正是 CDP 存在的意義所在。

## 一、cdpAdvancedQuicksort——用warp層級atomics與環狀緩衝區取代單執行緒遞迴

```cuda
__global__ void qsort_warp(unsigned *indata, unsigned *outdata, unsigned int offset, unsigned int len,
                           qsortAtomicData *atomicData, qsortRingbuf *atomicDataStack,
                           unsigned int source_is_indata, unsigned int depth) {
  unsigned int thread_id = threadIdx.x + (blockIdx.x << QSORT_BLOCKSIZE_SHIFT);
  unsigned int lane_id = threadIdx.x & (warpSize - 1);
  if (thread_id >= len) return;
  unsigned pivot = indata[offset + len / 2];
  // 每個warp各自統計自己負責的資料段中，比pivot小/大的元素各有多少個，
  // 用atomic操作在共用緩衝區中搶佔一段獨立的輸出空間，再把資料寫入對應位置
}
```
相較於 [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]] 中每次切分只用 1 個執行緒（`<<<1,1>>>`）的簡化版 quicksort，`cdpAdvancedQuicksort` 是一個更貼近實際生產使用的版本：以**整個 warp 為單位**平行處理資料切分（而非單一執行緒），並用 atomic 操作搶佔一塊「環狀緩衝區（ring buffer）」空間來存放中間結果，避免過度頻繁地呼叫 `cudaMalloc`／啟動新 kernel 所帶來的額外開銷。`ringbufFree()` 函式示範環狀緩衝區配合 atomic 計數器追蹤「目前使用中」與「可釋放」空間的手法，是 GPU 端管理動態工作佇列常見的無鎖（lock-free）資料結構設計模式。

## 二、cdpBezierTessellation——依曲率自適應決定細分密度

```cuda
__global__ void computeBezierLinesCDP(BezierLine *bLines, int nLines) {
  int lidx = threadIdx.x + blockDim.x * blockIdx.x;
  if (lidx < nLines) {
    // 曲率估計：控制點偏離「起訖點連線中點」的程度，偏離越大代表曲線越彎曲
    float curvature = length(bLines[lidx].CP[1] - 0.5f*(bLines[lidx].CP[0]+bLines[lidx].CP[2]))
                     / length(bLines[lidx].CP[2] - bLines[lidx].CP[0]);
    int nTessPoints = min(max((int)(curvature * 16.0f), 4), MAX_TESSELLATION);  // 曲率越高，細分點數越多

    if (bLines[lidx].vertexPos == NULL) {
      bLines[lidx].nVertices = nTessPoints;
      cudaMalloc((void **)&bLines[lidx].vertexPos, nTessPoints * sizeof(float2));  // 裝置端直接呼叫cudaMalloc配置
    }
    // 關鍵：依剛算出的細分點數，動態決定子kernel的grid大小並啟動
    computeBezierLinePositions<<<ceilf((float)bLines[lidx].nVertices / 32.0f), 32>>>(lidx, bLines, bLines[lidx].nVertices);
  }
}
```
每條貝茲曲線（Bezier curve）該用多細的線段去逼近，取決於它實際的彎曲程度（曲率）——越彎曲的曲線需要越多細分點才能平滑呈現，越平直的曲線用少量點即可。這正是 CDP 最直接的應用場景：第一個 kernel（`computeBezierLinesCDP`）先針對每一條線各自算出需要的細分點數，**算完才知道接下來該啟動多大規模的第二個 kernel**（`computeBezierLinePositions`，實際計算每個細分點座標）——如果沒有 CDP，host 端必須先把所有曲線的曲率都算完、取得細分點數後，再重新啟動一次 kernel，徒增一次往返；有了 CDP，每條曲線可以各自獨立地、動態地決定並啟動自己需要的子 kernel 規模，不同曲線之間完全平行，互不等待。

## 三、cdpQuadtree——依點數分布遞迴決定是否需要繼續細分空間

```cuda
__global__ void build_quadtree_kernel(Quadtree_node *nodes, Points *points, Parameters params) {
  // ...用warp投票（tile32.ballot）平行統計目前節點內的點，各自落在左上/右上/左下/右下哪個象限...
  if (params.depth >= params.max_depth || num_points <= params.min_points_per_node) {
    return;   // 點數已經夠少，或已達最大深度，這個節點不再繼續細分，成為葉節點
  }
  // ...建立4個子節點、設定各自的bounding box與點的範圍...
  build_quadtree_kernel<NUM_THREADS_PER_BLOCK><<<4, NUM_THREADS_PER_BLOCK, smem_size>>>(
      &children[child_offset], points, Parameters(params, true));   // 關鍵：一次啟動4個子區塊，各自對應一個象限
}
```
四元樹（Quadtree）是一種遞迴空間分割資料結構：把一塊 2D 空間依點的分布密度遞迴切成四個象限，點數多的象限繼續再切，點數少的象限（或已達最大深度）停止細分成為葉節點——這是典型的「**樹的形狀完全取決於資料分布**，必須在執行期才能知道」的問題。每個 GPU 區塊（block）負責四元樹中的一個節點：用 `cg::tiled_partition<32>` 搭配 warp 投票指令（`tile32.ballot()`）平行統計自己節點內的點各自落在哪個象限（這是 [[CUDA125-SMP-0Intro-warp-vote]] 類投票指令在真實資料結構建構中的實際應用），接著若判斷還需要繼續細分，就用 `<<<4, ...>>>` 一次性啟動 4 個子區塊的子 kernel，分別對應新產生的 4 個象限節點——整棵樹就這樣由每個節點自行決定「我是否需要繼續長出 4 個子節點」，完全不需要 host 端介入管理遞迴的層數或節點數量，是 CDP 用於建構不規則遞迴資料結構的教科書範例。

## CDP 進階應用的共通主題

這三篇範例共同點出 CDP 真正該被使用的場景特徵：**平行工作量或平行結構本身，必須依賴運算中途才能得知的資料內容來決定**（quicksort 的切分點位置、貝茲曲線的曲率、四元樹各象限的點數分布），而非在啟動前就能靜態算出。對於這類問題，CDP 讓遞迴或自適應邏輯能直接寫成接近循序程式的遞迴函式風格，交由 GPU 自己管理展開的深度與廣度；相對地，cdpAdvancedQuicksort 也示範了當遞迴層數可能很多、頻繁啟動子 kernel 開銷不可忽視時，用 warp 層級批次處理搭配無鎖環狀緩衝區來分攤這個開銷，是比「每次遞迴都重新啟動」更具生產等級效能考量的折衷設計。

## 相關筆記

- [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]]（CDP基礎，單執行緒版quicksort與本篇warp層級版本的對照）
- [[CUDA125-SMP-2Concepts-13-particles]]（均勻網格空間分割做碰撞檢測，與本篇四元樹的「依密度自適應細分」空間分割形成對照：均勻網格是固定格子大小，四元樹是依資料分布動態決定細分程度）
