---
title: CUDA Programming Guide 05 - Performance Guidelines
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA 12.6 效能調校準則：最大化 Utilization、Memory Throughput、Instruction Throughput
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - 效能調校
  - Occupancy
  - MemoryOptimization
  - InstructionOptimization
---

## 5.1 整體策略

效能調校的三個主軸，依序處理：

```
1. 最大化平行度（Maximize Parallelism / Utilization）
2. 最大化記憶體吞吐量（Maximize Memory Throughput）
3. 最大化指令吞吐量（Maximize Instruction Throughput）
```

> 先用 profiler（Nsight Compute / Nsight Systems）找瓶頸，再針對性最佳化。

相關筆記：[[Optimization_Techniques]] · [[Nsight_Compute_在_Linux_預設下需要開啟_GPU_硬體效能計數器的權限]]

---

## 5.2 最大化 Utilization

### 5.2.1 應用層級

- 讓 CPU 與 GPU 並行執行（使用 Stream 與非同步 API）
- 多 GPU 分工

### 5.2.2 裝置層級

讓 SM 保持忙碌：

- **Occupancy**：增加駐留 warp 數量
  - 減少 register 使用（`-maxrregcount`）
  - 減少 shared memory 使用（動態配置或拆分 block）
  - 調整 block 大小（通常 128～256 thread 為基準）

```
// 建議 block size 為 32 的倍數，且 ≥ 2×(SM 最大 warp 數)
dim3 block(256);  // 256 = 8 warp
dim3 grid((N + 255) / 256);
```

### 5.2.3 Multiprocessor 層級

確保 SM 有足夠工作：

- Grid 中的 block 數量 >> SM 數量（通常至少 2×）
- 若 block 數少，部分 SM 閒置
- Block 大小 × Grid 大小 = 總 thread 數，需覆蓋整個資料集

---

## 5.3 最大化 Memory Throughput

### 優先使用快速記憶體

```
Register（最快）
  ↓
Shared Memory / L1 Cache
  ↓
L2 Cache
  ↓
Global Memory（最慢，~400-700 cycles latency）
  ↓
Host Memory（透過 PCIe，極慢）
```

相關筆記：[[memory_hierarchy]] · [[GPU記憶體讀取路徑]] · [[GPU記憶體寫入路徑]]

### 5.3.1 Global Memory 存取最佳化

**Coalescing（合併存取）**：

```cpp
// ✅ 好：stride-1，全合併
int val = array[threadIdx.x + blockIdx.x * blockDim.x];

// ❌ 壞：stride-N，每個 thread 存取相隔 N 個元素
int val = array[(threadIdx.x + blockIdx.x * blockDim.x) * stride];
```

**Alignment**：資料起始位址需對齊 32、64 或 128 bytes（視 warp size 與資料型別）

**Structure of Arrays（SoA）vs Array of Structures（AoS）**：

```cpp
// ❌ AoS：存取 x 欄位時，y/z 也被載入（浪費頻寬）
struct Point { float x, y, z; };
Point pts[N];

// ✅ SoA：存取 x 欄位時全合併
float xs[N], ys[N], zs[N];
```

### 5.3.2 Shared Memory 最佳化

- 分塊（Tiling）：將 global memory 子矩陣載入 shared memory 後再運算
- 避免 Bank Conflict（見 [[Bank_Conflict_記憶庫衝突]]）
- Padding：在 shared memory 陣列末尾加 1 個元素來錯開 bank

```cpp
__shared__ float tile[TILE_SIZE][TILE_SIZE + 1];  // +1 避免 bank conflict
```

### 5.3.3 L2 快取管理（CC 8.0+）

```cpp
// 設定持久化快取大小
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persisting_size);

// 設定 access policy window（見 Ch03）
```

### 5.3.4 Texture 與 Constant Memory

- **Constant Memory（64KB）**：適合 broadcast 型存取（所有 thread 讀同一位址）
- **Texture Memory**：有硬體快取，適合具空間局部性的 2D 存取

---

## 5.4 最大化 Instruction Throughput

### 5.4.1 Arithmetic Instruction Throughput

| 操作 | Throughput（相對） |
|------|-------------------|
| `float` FMA（FFMA） | 最高（1 op/cycle/CUDA core） |
| `double` | 通常為 float 的 1/2 或 1/32（依架構） |
| `int` multiply | 較低 |
| Special（sin/cos/exp） | 低（使用 SFU，有限數量） |

**建議**：

- 優先使用 `float` 而非 `double`（除非精度必要）
- 使用快速數學函式：`__sinf()`, `__expf()`, `__fdividef()` 等（精度略降，速度大增）
- 啟用 `-use_fast_math`（等同全部替換為快速版本）

相關筆記：[[cuda_fmaf]]

### 5.4.2 Control Flow Instruction

**Warp Divergence 最小化**：

```cpp
// ❌ 分支依 thread 編號而定 → Divergence
if (threadIdx.x % 2 == 0) { ... } else { ... }

// ✅ 分支依 warp 為單位 → 無 Divergence
if (threadIdx.x / 32 % 2 == 0) { ... } else { ... }
```

**Loop Unrolling**：

```cpp
#pragma unroll 4
for (int i = 0; i < N; i++) { ... }
```

相關筆記：[[loop_unrolling_CUDA]] · [[loop_unrolling]]

### 5.4.3 Synchronization

- `__syncthreads()` 有代價，只在必要時使用
- 若只需部分 thread 同步，優先使用 `__syncwarp()` 或 Cooperative Groups 的細粒度同步

---

## 5.5 Minimize Memory Thrashing

- 避免頻繁的 `cudaMalloc` / `cudaFree`（代價高）
- 使用 **Memory Pool**（`cudaMallocAsync` / `cudaFreeAsync`）重用記憶體

```cpp
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, device);
cudaMallocAsync(&ptr, size, pool, stream);
cudaFreeAsync(ptr, stream);
```

- 對於固定大小的 kernel，預先配置一次記憶體反覆使用

---

## 快速 Checklist

- [ ] 使用 profiler 確認瓶頸（Memory bound vs Compute bound）
- [ ] Grid 大小夠大（block 數 >> SM 數）
- [ ] Block 大小為 32 的倍數（通常 128~256）
- [ ] Global memory 存取 coalesced
- [ ] 使用 shared memory 做 tiling
- [ ] 避免 shared memory bank conflict（+padding）
- [ ] 減少 register 壓力以提升 occupancy
- [ ] 分支避免 warp divergence
- [ ] 使用快速數學函式（`__sinf` 等）
- [ ] 使用 Memory Pool 避免頻繁 alloc/free
