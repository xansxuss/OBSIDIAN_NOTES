---
title: CUDA Programming Guide 03 - Programming Interface
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA 12.6 程式介面：NVCC 編譯、Runtime API、記憶體管理、Stream、Graph、多裝置系統
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - CUDARuntime
  - CUDAMemory
  - CUDAStream
  - CUDAGraph
  - NVCC
---

## 3.1 NVCC 編譯流程

CUDA 程式包含 host 與 device 程式碼混合，NVCC 負責拆分：

```
.cu → NVCC → host code (gcc/cl) + device PTX/cubin
```

### 離線編譯（Offline Compilation）

- **cubin**：針對特定 Compute Capability 的二進位，僅相容同大版本、較高小版本的裝置
- **PTX**：中間表示，可由驅動 JIT 編譯到目標架構，支援未來裝置
- **fatbinary**：同時嵌入多個 PTX + cubin，執行時選擇最佳版本

常用編譯旗標：

| 旗標 | 說明 |
|------|------|
| `-arch=sm_XX` | 指定虛擬架構（影響 `__CUDA_ARCH__`） |
| `-code=sm_XX` | 指定實體架構輸出 |
| `-gencode arch=...,code=...` | 一次指定多架構 |
| `--ptx` | 只輸出 PTX |

### Just-In-Time 編譯

- 驅動在第一次載入時將 PTX JIT 為 cubin
- 結果會快取（`CUDA_CACHE_PATH`），後續重用
- 可用 `CUDA_FORCE_PTX_JIT=1` 強制每次 JIT（測試用）

---

## 3.2 CUDA Runtime

Header：`<cuda_runtime.h>`，使用前不需明確初始化，第一次呼叫時自動 init。

> CUDA 12.0 起：`cudaSetDevice()` 會主動初始化 runtime 與 primary context。

### 3.2.1 裝置記憶體管理

```cpp
// 配置 / 釋放
cudaMalloc(void** devPtr, size_t size);
cudaFree(void* devPtr);

// 傳輸
cudaMemcpy(dst, src, size, cudaMemcpyKind);
// Kind: H2D / D2H / D2D / Default

// 2D 配置（對齊 pitch）
cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height);
cudaMemcpy2D(...);

// 3D
cudaMalloc3D / cudaMemcpy3D
```

相關筆記：[[cuda_memory]] · [[CPP&CUDA資料對齊]] · [[unlock_gpu_performance_global_memory_access_in_cuda]]

### 3.2.2 L2 快取管理（CC 8.0+）

- 可保留一部分 L2 給「持續存取（persisting）」資料
- 透過 `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size)` 設定
- **Access Policy Window**：指定一段記憶體區間的快取命中策略

```cpp
cudaStreamAttrValue attr;
attr.accessPolicyWindow.base_ptr  = devPtr;
attr.accessPolicyWindow.num_bytes = window_size;
attr.accessPolicyWindow.hitRatio  = 0.6f;   // 60% 進 L2
attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

相關筆記：[[Bank_Conflict_記憶庫衝突]] · [[GPU記憶體讀取路徑]] · [[GPU記憶體寫入路徑]]

### 3.2.3 Shared Memory

- 位於晶片上，延遲遠低於 global memory
- 以 `__shared__` 宣告，或動態宣告 `extern __shared__ float s[]`
- 動態大小在 kernel 啟動時以第三個 `<<<>>>` 參數指定（bytes）

矩陣乘法最佳化範例概念：

```cpp
__global__ void matMul(float* A, float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    // 分塊載入 → 計算 → 累加
}
```

### 3.2.4 Distributed Shared Memory（CC 9.0+）

- Cluster 內的 block 可直接讀寫彼此的 shared memory
- 適合直方圖等 scatter/gather 型態的運算
- 使用 `cluster.map_shared_rank()` 存取其他 block 的共享記憶體指標

### 3.2.5 Page-Locked（Pinned）Host Memory

固定（pinned）的主機記憶體：

```cpp
cudaHostAlloc(void** pHost, size_t size, unsigned int flags);
// flags:
//   cudaHostAllocDefault        → 基本 pinned
//   cudaHostAllocPortable       → 對所有裝置有效
//   cudaHostAllocWriteCombined  → 傳輸加速，主機讀慢
//   cudaHostAllocMapped         → 映射到裝置位址空間

cudaFreeHost(void* ptr);

// 或固定既有記憶體
cudaHostRegister(void* ptr, size_t size, unsigned int flags);
cudaHostUnregister(void* ptr);
```

**Write-Combining Memory**：PCIe 傳輸可提升約 40%，但主機端 CPU 讀取極慢，不可使用 CPU 原子指令。

**Mapped Memory**：
```cpp
cudaSetDeviceFlags(cudaDeviceMapHost);  // 必須在任何 CUDA 呼叫前設定
cudaHostGetDevicePointer(&devPtr, hostPtr, 0);
```

### 3.2.6 Memory Synchronization Domains（Hopper / CUDA 12.0+）

- 防止通訊型 kernel 的 fence/flush 污染本地 kernel 的記憶體操作
- 透過啟動屬性設定域（Hopper 支援 4 個域）

```cpp
cudaLaunchAttribute attr;
attr.id = cudaLaunchAttributeMemSyncDomain;
attr.val.memSyncDomain = cudaLaunchMemSyncDomainRemote;
// 搭配 cudaLaunchKernelEx() 使用
```

---

## 3.3 非同步並行執行

### 3.3.1 Streams

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
cudaStreamDestroy(stream);

// 在 stream 上啟動
kernel<<<grid, block, 0, stream>>>(...);
cudaMemcpyAsync(dst, src, size, kind, stream);

// 同步
cudaStreamSynchronize(stream);   // 等待單一 stream
cudaDeviceSynchronize();          // 等待所有 stream
```

相關筆記：[[cudaStream_t]] · [[cudaStreamCreateWithFlags]]

**NULL stream（預設 stream）**：與同裝置的所有 stream 同步，不建議在效能敏感路徑使用。

### 3.3.2 Events

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, stream);
kernel<<<...>>>();
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);  // 取得執行時間
cudaEventDestroy(start);
cudaEventDestroy(stop);
```

### 3.3.3 CUDA Graphs

將一連串操作（kernel、memcpy、memset）捕捉為 DAG，一次提交，減少 CPU overhead：

```cpp
// 方法一：Stream Capture
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
// ... 操作 ...
cudaGraph_t graph;
cudaStreamEndCapture(stream, &graph);

// 方法二：手動建構節點
cudaGraphCreate(&graph, 0);
cudaGraphAddKernelNode(&node, graph, deps, numDeps, &nodeParams);

// 實體化與執行
cudaGraphExec_t exec;
cudaGraphInstantiate(&exec, graph, 0);
cudaGraphLaunch(exec, stream);
cudaGraphExecDestroy(exec);
cudaGraphDestroy(graph);
```

### 3.3.4 Programmatic Dependent Launch（CC 9.0+）

讓同一 stream 中前後 kernel 在某些條件下重疊執行，降低延遲：

```cpp
cudaTriggerProgrammaticLaunchCompletion();  // 在第一個 kernel 中呼叫，提示可提前啟動後繼 kernel
```

---

## 3.4 多裝置系統

```cpp
int deviceCount;
cudaGetDeviceCount(&deviceCount);

cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

cudaSetDevice(device);  // 切換目前 thread 綁定的裝置
cudaGetDevice(&current);
```

**Peer-to-Peer（P2P）**：

```cpp
int canAccess;
cudaDeviceCanAccessPeer(&canAccess, deviceA, deviceB);
cudaDeviceEnablePeerAccess(deviceB, 0);  // A 可直接讀寫 B 的記憶體
cudaMemcpyPeer(dst, dstDev, src, srcDev, size);
```

---

## 3.5 Unified Virtual Address Space

CUDA 7.0+ 在 64-bit 系統上，host 與所有裝置共享同一虛擬位址空間：

- `cudaPointerGetAttributes()` 可查詢指標屬於哪個裝置
- `cudaMemcpy` 可自動判斷方向（`cudaMemcpyDefault`）

---

## 3.6 Texture 與 Surface Memory

- **Texture**：唯讀，有硬體過濾、位址模式（wrap/clamp/mirror）、mipmap
- **Surface**：可讀寫，使用 `surface<void, dim>` 物件

```cpp
// Texture Object API（建議）
cudaTextureDesc texDesc = {};
texDesc.addressMode[0] = cudaAddressModeWrap;
texDesc.filterMode     = cudaFilterModeLinear;
texDesc.readMode       = cudaReadModeElementType;
cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
```

---

## 備註

- [[CUDA_roadmap]] 有完整學習路線
- Runtime API 與 Driver API 可混用，但不可同時操作同一 context
- 完整函式簽章見 [[cuda_reference]]
