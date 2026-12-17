---
title: "CUDA C Best Practices Guide Ch09 - Memory Optimizations"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#memory-optimizations"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 記憶體優化全攻略：Host-Device 傳輸、Pinned Memory、Coalescing、Shared Memory、L2 Cache 管理與各記憶體空間最佳使用策略。"
categorization: "GPU/CUDA/記憶體優化"
tags:
  - CUDA
  - BestPractices
  - 記憶體優化
  - Coalescing
  - SharedMemory
  - 頻寬
---

## 章節概覽

記憶體優化是效能改善中**最重要的領域**，目標是最大化頻寬利用率：盡量使用快速記憶體（Shared/Register），盡量避免慢速存取（Global/Local）。

---

## 9.1 Host-Device 資料傳輸

> 🔴 **High Priority**：盡量減少 Host 與 Device 之間的資料傳輸，即使某些 Kernel 在 GPU 上執行沒有加速效益。

**頻寬比較（PCIe x16 Gen3 vs HBM2）**：
| 路徑 | 峰值頻寬 |
|------|---------|
| Host ↔ Device（PCIe x16 Gen3）| ~16 GB/s |
| Device 記憶體 ↔ GPU | ~898 GB/s（V100）|

**關鍵策略**：
- 中間資料結構在 Device 上建立、使用、銷毀，不要傳回 Host
- 將多次小傳輸合併成一次大傳輸（批次化）
- 使用 Pinned Memory 提升 PCIe 傳輸頻寬

---

### 9.1.1 Pinned Memory（鎖頁記憶體）

**鎖頁記憶體**（Page-locked / Pinned Memory）是 PCIe 傳輸最快的方式：
- PCIe x16 Gen3 可達約 **12 GB/s**（vs 一般分頁記憶體更低）
- 使用 `cudaHostAlloc()` 分配，或 `cudaHostRegister()` 鎖定已分配的記憶體

> ⚠️ **警告**：過度使用 Pinned Memory 會拖慢整體系統效能。鎖頁操作的開銷遠高於一般記憶體分配，請測試後調整用量。

---

### 9.1.2 非同步傳輸與計算重疊（Streams）

`cudaMemcpy()` 是**阻塞**傳輸；`cudaMemcpyAsync()` 是**非阻塞**傳輸（需 Pinned Memory + non-default stream）。

**基本重疊模式**（Host 計算與 Device 傳輸重疊）：

```c
cudaMemcpyAsync(a_d, a_h, size, cudaMemcpyHostToDevice, 0);  // stream 0
kernel<<<grid, block>>>(a_d);  // stream 0
cpuFunction();  // 與上面兩者重疊執行
```

**進階分段管線**（Staged Concurrent Copy and Execute）：

```c
size = N * sizeof(float) / nStreams;
for (int i = 0; i < nStreams; i++) {
    int offset = i * N / nStreams;
    cudaMemcpyAsync(a_d + offset, a_h + offset, size, dir, stream[i]);
    kernel<<<N/(nThreads*nStreams), nThreads, 0, stream[i]>>>(a_d + offset);
}
```

**時間估算**：當執行時間 `tE > 傳輸時間 tT` 時，分段版本總時間 ≈ `tE + tT/nStreams`。

**Non-default stream 是重疊的前提**：
- Default stream（stream 0）具序列化行為，前後所有操作完成才能繼續
- 真正的 GPU 內非同步重疊必須使用 non-zero stream ID
- GPU 硬體限制：1 個 Copy Engine → 1個非同步傳輸 + Kernel 並行；2 個 Copy Engine → H2D + D2H + Kernel 三路並行

---

### 9.1.3 Zero Copy

Zero Copy 讓 GPU Kernel 直接存取 Host 記憶體（透過 PCIe）。

> 💡 **Low Priority**：僅對 Integrated GPU（CPU/GPU 共享記憶體）有穩定效能提升。Discrete GPU 上只有特定情況有利（一次性讀寫、Coalesced 存取）。

```c
cudaSetDeviceFlags(cudaDeviceMapHost);
cudaHostAlloc(&a_h, nBytes, cudaHostAllocMapped);
cudaHostGetDevicePointer(&a_map, a_h, 0);
kernel<<<gridSize, blockSize>>>(a_map);  // 直接用 device pointer 存取 host 記憶體
```

> ⚠️ 重複存取相同記憶體會造成重複 PCIe 傳輸，考慮手動緩存到 Device 記憶體。

---

### 9.1.4 Unified Virtual Addressing (UVA)

CUDA 4.0+ 在 64-bit 平台上支援 UVA，Host 和 Device 記憶體共用單一位址空間，`cudaMemcpy()` 可自動判斷方向。

---

## 9.2 Device 記憶體空間

### 記憶體特性總表

| 記憶體類型 | 位置 | 快取 | 存取 | 作用域 | 生命週期 |
|-----------|------|------|------|--------|---------|
| **Register** | On-chip | - | R/W | 1 thread | Thread |
| **Local** | Off-chip | Yes†† | R/W | 1 thread | Thread |
| **Shared** | On-chip | - | R/W | Block 內所有 thread | Block |
| **Global** | Off-chip | † | R/W | 所有 thread + Host | Host 分配 |
| **Constant** | Off-chip | Yes | R | 所有 thread + Host | Host 分配 |
| **Texture** | Off-chip | Yes | R | 所有 thread + Host | Host 分配 |

†Compute 6.0/7.x 預設 L1+L2 快取；較低 CC 僅 L2  
††Compute 5.x 以外預設 L1+L2 快取

---

### 9.2.1 Global Memory Coalescing

> 🔴 **High Priority**：盡可能確保 Global Memory 存取是 Coalesced（合并的）。

**Compute Capability 6.0+ 規則**：一個 Warp 的 concurrent 存取合并成所需的 **32-byte transaction** 數量（最小傳輸單位 32 bytes）。

**三種存取模式比較（Tesla V100）**：

| 模式 | 有效頻寬 | 說明 |
|------|---------|------|
| 對齊循序存取（偏移=0或8的倍數）| ~790 GB/s | 4個32-byte transactions |
| 非對齊循序存取（其他偏移）| ~711 GB/s | 5個32-byte transactions（L1 reuse 緩解） |
| Stride-2 存取 | ~50% 效率 | 每 warp 需 8 個 L2 segments |
| Stride 增大 | 趨近 1/32 效率 | 最壞 32 個 32-byte segments/warp |

**Stride 存取的解決方案**：使用 Shared Memory 中轉，重排存取模式。

---

### 9.2.2 L2 Cache 管理（Compute Capability 8.0+，CUDA 11.0）

新功能：可將部分 L2 Cache 劃為 **Persistent（常駐）**存取區域。

```c
// 設定最大 L2 常駐區域
cudaGetDeviceProperties(&prop, device_id);
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prop.persistingL2CacheMaxSize);  // e.g., 30 MB

// 設定 Stream 的存取策略
cudaStreamAttrValue stream_attr;
stream_attr.accessPolicyWindow.base_ptr  = ptr;
stream_attr.accessPolicyWindow.num_bytes = num_bytes;    // 常駐資料大小
stream_attr.accessPolicyWindow.hitRatio  = 1.0;          // 命中率（0.0~1.0）
stream_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
stream_attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_attr);
```

**效能表現（NVIDIA Tesla A100，總 L2 = 40 MB）**：
- 設 L2 常駐區 = 30 MB
- 常駐資料 ≤ 30 MB：效能提升約 **50%**
- 常駐資料 > 30 MB：L2 thrashing，效能下降約 10%

**調優 hitRatio**（當資料超過常駐區時）：
```c
// 固定 num_bytes=20MB，調整 hitRatio 使隨機 20MB 常駐
stream_attr.accessPolicyWindow.num_bytes = 20*1024*1024;
stream_attr.accessPolicyWindow.hitRatio  = (20.0f * 1024 * 1024) / (freqSize * sizeof(int));
```

---

### 9.2.3 Shared Memory

**特性**：On-chip、低延遲、高頻寬（前提：無 Bank Conflict）。

#### Bank 衝突機制

Shared Memory 分為 32 個**記憶體 Bank**（Compute 5.x+，每個 bank 32-bit/clock）。
- **無衝突**：每個 thread 存取不同 bank → 全部並行
- **有衝突**：多個 thread 存取同一 bank → 序列化，頻寬除以衝突路數
- **廣播例外**：同一 warp 所有 thread 存取**同一位址** → 廣播，無懲罰

#### 矩陣乘法優化案例（C = AB，Tesla V100）

| 優化版本 | 有效頻寬 |
|---------|---------|
| 無優化（直接 Global Memory）| 119.9 GB/s |
| Shared Memory 緩存 A tile（消除重複 Global 讀取）| 144.4 GB/s |
| Shared Memory 同時緩存 A 和 B tile | 195.5 GB/s |

> 💡 **Medium Priority**：使用 Shared Memory 避免從 Global Memory 重複讀取。

```c
// 最優版本：緩存 A 和 B tile
__global__ void sharedABMultiply(float *a, float *b, float *c, int N) {
    __shared__ float aTile[TILE_DIM][TILE_DIM], bTile[TILE_DIM][TILE_DIM];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    aTile[threadIdx.y][threadIdx.x] = a[row*TILE_DIM + threadIdx.x];
    bTile[threadIdx.y][threadIdx.x] = b[threadIdx.y*N + col];
    __syncthreads();  // 必須！跨 warp 寫入後讀取
    for (int i = 0; i < TILE_DIM; i++)
        sum += aTile[threadIdx.y][i] * bTile[i][threadIdx.x];
    c[row*N + col] = sum;
}
```

#### C = AAT 與 Bank Conflict 修復

問題：轉置讀取造成 stride-32 存取 → 32路 bank conflict。

**修復**：padding shared memory array 加一列：
```c
__shared__ float transposedTile[TILE_DIM][TILE_DIM + 1];  // +1 padding!
```

效果（Tesla V100）：
| 版本 | 頻寬 |
|------|------|
| 無優化（Global Memory stride）| 12.8 GB/s |
| Shared Memory coalesced 讀取（有 bank conflict）| 140.2 GB/s |
| Shared Memory + padding（消除 bank conflict）| 199.4 GB/s |

#### 非同步複製到 Shared Memory（CUDA 11.0+）

`__pipeline_memcpy_async()` 實現 Global → Shared 的硬體加速非同步複製（A100+）：
- 繞過中間 Register，減少 Register Pressure
- 可選擇 bypass L1 cache（element size = 16 bytes 時）
- 效能最佳配置：element size = **8 或 16 bytes**

```c
__pipeline_memcpy_async(&shared[i], &global[i], sizeof(T));
__pipeline_commit();
__pipeline_wait_prior(0);  // 等待所有 pipeline 操作完成
```

---

### 9.2.4 Local Memory

- 物理位置：**Off-chip**（儘管名稱是 "local"）
- 存取速度 ≡ Global Memory（高延遲）
- 由 nvcc 自動分配：過大的 struct/array、動態索引的 array
- 使用 `-ptx` 或 `-keep` 編譯可在 PTX 看到 `.local` 宣告
- `--ptxas-options=-v` 可報告每個 kernel 的 lmem 使用量

---

### 9.2.5 Texture Memory

- Off-chip 但有快取，針對 **2D 空間局部性**優化
- Texture fetch：cache hit → 只讀 texture cache；cache miss → 一次 device memory read
- 特殊功能（tex1D/tex2D/tex3D）：雙線性插值、Normalized 座標、邊界處理（Clamp/Wrap）
- **注意**：Kernel 中如果對同一記憶體寫入後又用 texture 讀取，結果未定義（texture cache 不會自動 invalidate）

---

### 9.2.6 Constant Memory

- 總容量：**64 KB**（全裝置共用）
- 有快取；cache hit → 低延遲；cache miss → 一次 device memory read
- **最佳使用場景**：同一 Warp 中所有 thread 存取**相同位址**（等同 Register 速度）
- 存取不同位址的多個 thread：序列化，代價與唯一位址數成正比

---

### 9.2.7 Registers

- Zero extra clock cycles（無額外時脈開銷），除非有 Read-After-Write 相依
- 控制 Register 用量：
  - 編譯選項：`-maxrregcount=N`
  - Kernel 標記：`__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`
- Register 壓力（Register Pressure）：超出可用量時 spill 到 Local Memory（慢！）

---

## 9.3 記憶體分配

`cudaMalloc()` / `cudaFree()` 是**昂貴操作**，建議改用流式有序池分配器：

```c
cudaMallocAsync(&ptr, size, stream);  // 在 stream 中非同步分配
cudaFreeAsync(ptr, stream);           // 在 stream 中非同步釋放
```

---

## 9.4 NUMA 最佳實踐

Linux AutoNUMA 可能影響 GPU 效能。建議手動調整：

```bash
# IBM POWER9 範例（NUMA nodes 0, 8 是 CPU）
numactl --membind=0,8
```

---

## 優先級總結

| 優先級 | 策略 |
|--------|------|
| 🔴 High | 最小化 Host-Device 傳輸 |
| 🔴 High | Global Memory Coalesced 存取 |
| 🟡 Medium | 用 Shared Memory 避免重複 Global 讀取 |
| 🟢 Low | Zero Copy（僅 Integrated GPU 建議） |

## 相關章節

- [[CUDA-BestPractices-08-PerformanceMetrics]]：頻寬測量方法
- [[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]]：Occupancy 與 block 大小
