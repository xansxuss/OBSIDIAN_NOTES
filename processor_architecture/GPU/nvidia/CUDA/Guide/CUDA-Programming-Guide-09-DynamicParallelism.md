---
title: CUDA Dynamic Parallelism（Ch09）
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#cuda-dynamic-parallelism
author: NVIDIA
published: 2024-08-01
created: 2026-11-07
description: GPU 上直接發射子 Kernel 的 Dynamic Parallelism 機制，包含 Parent/Child Grid、特殊 Stream 與記憶體一致性規則。
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - dynamic-parallelism
  - kernel-launch
  - CDP
  - recursive-kernel
---

## 概覽

Dynamic Parallelism（動態平行）讓 CUDA kernel **在 GPU 上直接發射子 kernel**，不需回到 CPU。
- 需要 Compute Capability ≥ 3.5
- CUDA 11.6 後 `cudaDeviceSynchronize()` 在 device code 中被 **deprecated**，CC ≥ 9.0 完全移除
- 使用 `cudaStreamTailLaunch` 取代原有的顯式同步

## Parent / Child Grid 關係

```
Host -> Parent Grid -> Child Grid(s)
```

- Parent Grid 未完成前，所有 Child Grid 必須先完成（隱式同步）
- Parent 與 Child 共用 **Global / Constant Memory**，但各自有獨立的 **Shared / Local Memory**

### 記憶體一致性時機

| 場景 | 保證 |
|------|------|
| Child 啟動當下 | Child 看見 Parent 在此之前的所有寫入 |
| Child 完成後 | Child 的寫入只能透過 `cudaStreamTailLaunch` 傳回給 Parent |
| 並行存取 | Undefined Behavior |

```cpp
__global__ void tail_launch(int *data) {
    data[threadIdx.x] = data[threadIdx.x] + 1;
}
__global__ void child_launch(int *data) {
    data[threadIdx.x] = data[threadIdx.x] + 1;
}
__global__ void parent_launch(int *data) {
    data[threadIdx.x] = threadIdx.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        child_launch<<< 1, 256 >>>(data);
        // 用 TailLaunch 取得 child 完成後的結果
        tail_launch<<< 1, 256, 0, cudaStreamTailLaunch >>>(data);
    }
}
```

## 特殊 Stream 類型（CUDA 12.x 新增）

### NULL Stream（隱式 Stream）
- Thread Block 內共用（不同 Block 的 NULL Stream 可能並行）
- 無跨 Stream 的 barrier 語義（不同於 Host 端）

### `cudaStreamFireAndForget`
- 立即排程，**不等待前一個 Grid 完成**
- 無法記錄/等待 Event
- 兩個 fire-and-forget launch **不互相等待**

```cpp
__global__ void P() {
    C1<<< ..., cudaStreamFireAndForget >>>(...); // C1, C2 可能並行
    C2<<< ..., cudaStreamFireAndForget >>>(...);
}
```

### `cudaStreamTailLaunch`
- 等待 Parent Grid 及其所有子孫 Grid 完成後才啟動
- 用於**取代** `cudaDeviceSynchronize()` 在 device code 中的角色
- 同一個 tail stream 中的第二個 launch 等待第一個完成

```cpp
// C2 等 C1 完成後才啟動
__global__ void P() {
    C1<<< ..., cudaStreamTailLaunch >>>(...);
    C2<<< ..., cudaStreamTailLaunch >>>(...);
}
```

**並行 Tail Launch 範式：**
```cpp
__global__ void Dispatcher() {
    C1<<< ..., cudaStreamFireAndForget >>>();  // C1, C2 並行
    C2<<< ..., cudaStreamFireAndForget >>>();
}
__global__ void Parent() {
    Dispatcher<<< ..., cudaStreamTailLaunch >>>();
}
```

## Device API 支援清單

| API | 說明 |
|-----|------|
| `cudaMalloc` / `cudaFree` | 支援，但不能跨 host/device free |
| `cudaMemcpyAsync` | 僅 device-to-device |
| `cudaStreamCreateWithFlags` | 必須傳 `cudaStreamNonBlocking` |
| `cudaEventCreateWithFlags` | 必須傳 `cudaEventDisableTiming` |
| `cudaStreamWaitEvent` | 支援 |
| `cudaEventSynchronize` | **不支援** |
| `cudaDeviceSynchronize` | CC ≥ 9.0 移除 |
| `cudaSetDevice` | **不支援**（只能操作當前裝置） |

## 編譯連結

```bash
# 自動連結 libcudadevrt（靜態函式庫）
nvcc -arch=sm_70 -rdc=true dynamic_parallelism.cu -o app
```

## 重要限制

1. **Local Memory 不可傳給子 Kernel** — 必須用 `__device__` 全域變數或 `cudaMalloc`
2. **不支援 Texture/Surface 的動態建立** — 只能使用 host 建立後傳入的物件
3. **不支援 Module-scope (Legacy) Texture** 在 device-launched kernel 中
4. **不支援多 GPU** — device runtime 只能操作當前裝置（可查詢其他裝置屬性）

## 使用時機

| 適合 | 不適合 |
|------|--------|
| 遞迴演算法（QuickSort、Octree） | 簡單的資料平行 |
| 資料驅動的動態任務生成 | 固定結構的 nested loop |
| 減少 Host-Device 往返 | 需要精確同步多個子 kernel 結果 |

> **注意：** CUDA 12.x 以後建議使用 `cudaStreamTailLaunch` 而非 `cudaDeviceSynchronize`，後者在未來版本將完全移除。

## 相關筆記

- [[CUDA_SIMT_執行模型與Coalesced_Memory_Access]]
- [[CUDA-Programming-Guide-03-ProgrammingInterface]] (Streams & Events 基礎)
- [[CUDA-Programming-Guide-08-CooperativeGroups]] (Grid-level sync 替代方案)
