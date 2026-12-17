---
title: CUDA Programming Guide 08 - Cooperative Groups
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA Cooperative Groups：細粒度同步、群組劃分、群組集合操作（reduce/scan/vote）
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - CooperativeGroups
  - 同步
  - WarpIntrinsics
---

## 概覽

Cooperative Groups（`#include <cooperative_groups.h>`）是 CUDA 9.0 引入的程式設計模型，提供比 `__syncthreads()` 更細粒度、更彈性的同步與群組操作。

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
```

---

## 8.1 Group 型別

| 型別 | 說明 | 取得方式 |
|------|------|---------|
| `thread_block` | 整個 block | `cg::this_thread_block()` |
| `thread_block_tile<N>` | warp 內固定大小 tile（N = 2/4/8/16/32） | `cg::tiled_partition<N>(block)` |
| `coalesced_group` | 動態聚集的 active thread | `cg::coalesced_threads()` |
| `grid_group` | 整個 grid（需 cooperative launch） | `cg::this_grid()` |
| `multi_grid_group` | 多 GPU grid（需 cooperative launch） | `cg::this_multi_grid()` |
| `cluster_group` | Cluster 內所有 block（CC 9.0+） | `cg::this_cluster()` |

---

## 8.2 Group Partitioning

```cpp
auto block = cg::this_thread_block();

// 固定大小分割（編譯期常數）
auto warp  = cg::tiled_partition<32>(block);  // warp
auto half  = cg::tiled_partition<16>(block);
auto quad  = cg::tiled_partition<4>(block);

// 動態大小分割（執行期）
auto tile = cg::tiled_partition(block, 8);  // size 8，型別為 thread_group

// 聚集目前 warp 內 active 的 thread
auto coalesced = cg::coalesced_threads();
```

---

## 8.3 Group 屬性

```cpp
auto g = cg::this_thread_block();

g.size();           // 群組大小（thread 數）
g.thread_rank();    // 本 thread 在群組中的序號（0-based）
g.is_valid();       // 群組是否合法
g.sync();           // 群組 barrier（相當於 __syncthreads 但更細粒度）
```

---

## 8.4 Group Collectives（集合操作）

需要 `#include <cooperative_groups/reduce.h>` 等子標頭。

### Reduce

```cpp
#include <cooperative_groups/reduce.h>

auto tile = cg::tiled_partition<32>(cg::this_thread_block());

float val = ...; // 每個 thread 的值
float sum = cg::reduce(tile, val, cg::plus<float>());   // 所有 thread 的加總
float mx  = cg::reduce(tile, val, cg::greater<float>()); // 最大值
```

### Scan（Inclusive/Exclusive）

```cpp
#include <cooperative_groups/scan.h>

float inclusive = cg::inclusive_scan(tile, val, cg::plus<float>());
float exclusive = cg::exclusive_scan(tile, val, cg::plus<float>());
```

### Vote（投票）

```cpp
// ballot：回傳 predicate 的位元遮罩
unsigned mask = cg::ballot(tile, threadIdx.x % 2 == 0);

// all / any
bool all_true = cg::all(tile, val > 0.f);
bool any_true = cg::any(tile, val > 0.f);
```

---

## 8.5 Grid-Level Synchronization（Cooperative Launch）

標準 `kernel<<<>>>` 只能在 block 內同步。若需跨 block 同步（整個 grid），需使用 Cooperative Launch：

```cpp
// 啟動方式（不用 <<<>>>）
void* args[] = { (void*)&d_data };
cudaLaunchCooperativeKernel((void*)kernel, grid, block, args, 0, stream);

// kernel 內部
__global__ void kernel(float* data) {
    auto grid = cg::this_grid();
    // ... 各 block 分別工作 ...
    grid.sync();  // 跨 block barrier
    // ... 繼續 ...
}
```

**限制**：
- 活躍 block 數 × block 大小 ≤ SM 最大執行緒數（否則死鎖）
- 需查詢 `cudaDevAttrCooperativeLaunch` 屬性確認支援

---

## 8.6 Cluster Group（CC 9.0+）

Cluster 內的 block 可以互相同步，並透過 Distributed Shared Memory 互訪：

```cpp
__cluster_dims__(2, 1, 1)  // 每個 cluster 包含 2 個 block
__global__ void kernel() {
    auto cluster = cg::this_cluster();
    cluster.sync();  // cluster 內所有 block 同步

    // 存取其他 block 的 shared memory
    auto dsmem = cluster.map_shared_rank(smem_ptr, rank);
}
```

---

## 實作範例：通用 Reduce

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ float blockReduce(float val) {
    __shared__ float smem[32];  // 最多 32 個 warp
    auto block = cg::this_thread_block();
    auto warp  = cg::tiled_partition<32>(block);

    // Step 1: warp-level reduce
    val = cg::reduce(warp, val, cg::plus<float>());

    // Step 2: 各 warp 的 lane 0 寫入 shared memory
    if (warp.thread_rank() == 0)
        smem[block.thread_rank() / 32] = val;
    block.sync();

    // Step 3: 第一個 warp 做最終 reduce
    int numWarps = block.size() / 32;
    val = (block.thread_rank() < numWarps) ? smem[block.thread_rank()] : 0.f;
    if (warp.meta_group_rank() == 0)
        val = cg::reduce(warp, val, cg::plus<float>());

    return val;  // 只有 thread 0 持有正確值
}
```

---

## 備註

- Cooperative Groups 是 [[CUDA_C++_atomic]] 與 Warp Intrinsics 的高層封裝
- 相關 Warp Shuffle 技巧見 [[CUDA-Programming-Guide-07-CppLanguageExtensions]]
- 整合 Barrier 與 memcpy_async 做 double-buffering 是進階用法
