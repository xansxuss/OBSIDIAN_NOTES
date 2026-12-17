---
title: Compute Capabilities 規格表（Ch16）
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#compute-capabilities
author: NVIDIA
published: 2024-08-01
created: 2026-11-07
description: 各 GPU Compute Capability (5.x~9.0) 的 SM 架構、功能支援表、技術規格與 Shared Memory 配置方式。
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - compute-capability
  - SM架構
  - Ampere
  - Hopper
  - Volta
  - Turing
---

## CC 功能支援對照（Table 20 摘要）

> ✓ = 支援，✗ = 不支援，- = 後續版本延續前代

| 功能 | 5.x | 6.x | 7.x | 8.x | 9.0 |
|------|-----|-----|-----|-----|-----|
| 32-bit Atomic（Global） | ✓ | ✓ | ✓ | ✓ | ✓ |
| 64-bit Atomic（Global） | ✓ | ✓ | ✓ | ✓ | ✓ |
| **128-bit Atomic（Global/Shared）** | ✗ | ✗ | ✗ | ✗ | ✓ |
| FP32 Atomic Add（Global/Shared） | ✓ | ✓ | ✓ | ✓ | ✓ |
| **FP64 Atomic Add（Global/Shared）** | ✗ | ✗ | ✓(7.0) | ✓ | ✓ |
| Warp Vote Functions | ✓ | ✓ | ✓ | ✓ | ✓ |
| Dynamic Parallelism | ✓ | ✓ | ✓ | ✓ | ✓ |
| **FP16 / BF16 操作** | ✗ | ✗(5.3✓) | ✓ | ✓ | ✓ |
| **Tensor Cores** | ✗ | ✗ | ✓(7.0) | ✓ | ✓ |
| **硬體加速 memcpy_async** | ✗ | ✗ | ✗ | ✓(8.0) | ✓ |
| **L2 Cache Residency Management** | ✗ | ✗ | ✗ | ✓(8.0) | ✓ |
| **Distributed Shared Memory** | ✗ | ✗ | ✗ | ✗ | ✓ |
| **Thread Block Cluster** | ✗ | ✗ | ✗ | ✗ | ✓ |
| **TMA（Tensor Memory Accelerator）** | ✗ | ✗ | ✗ | ✗ | ✓ |

## 技術規格速查（Table 21 關鍵欄位）

| 規格 | 5.x | 6.x | 7.x | 8.0/8.7 | 8.6/8.9 | 9.0 |
|------|-----|-----|-----|---------|---------|-----|
| 最大 threads/block | 1024 | 1024 | 1024 | 1024 | 1024 | 1024 |
| Warp size | 32 | 32 | 32 | 32 | 32 | 32 |
| Max blocks/SM | 32 | 32 | 32(7.5:16) | 32 | 16 | 32 |
| Max warps/SM | 64 | 64(6.0:32) | 64(7.5:32) | 64 | 48 | 64 |
| Max threads/SM | 2048 | 2048(6.0:1024) | 2048(7.5:1024) | 2048 | 1536 | 2048 |
| Registers/SM | 64K | 64K | 64K | 64K | 64K | 64K |
| **Shared Mem/SM（最大）** | 64KB(5.0)/96KB(5.2) | 64/96KB | **128KB(V)/96KB(T)** | **192KB(A100)** | **128KB** | **256KB** |
| Max Shared Mem/block | 48KB | 48/96KB | 96KB(V)/64KB(T) | 163KB/99KB | 163/99KB | 227KB |
| Shared Memory Banks | 32 | 32 | 32 | 32 | 32 | 32 |
| Constant Memory | 64KB | 64KB | 64KB | 64KB | 64KB | 64KB |
| Local Memory/thread | 512KB | 512KB | 512KB | 512KB | 512KB | 512KB |

## SM 架構明細

### CC 5.x（Maxwell）

- **128 CUDA cores**（FP32）+ 32 SFU + **4 warp schedulers**
- Unified L1/Texture cache：24KB（5.0）/ 32KB（5.2）
- Shared Memory：64KB（5.0）/ 96KB（5.2）

### CC 6.x（Pascal）

- 64（6.0）或 128（6.1/6.2）CUDA cores + 2/4 warp schedulers
- Shared Memory：64KB（6.0/6.2）/ 96KB（6.1）
- **NVLink 2.0**（P100） / **PCIe**（P40/P4）

### CC 7.x（Volta / Turing）— 重大變化

- **64 FP32** + 32 FP64 + 64 INT32 + **8 Tensor Cores（Volta）/ 更多（Turing）**
- **Independent Thread Scheduling** — warp 中每個 thread 獨立排程
- Unified Data Cache：128KB（Volta 7.0）/ 96KB（Turing 7.5）
- Shared Memory 可動態分配（`cudaFuncSetAttribute`）

#### Volta 移植注意事項

```cpp
// Pascal 以前：可能不安全（warp-synchronous 假設）
__shared__ float s[N];
s[tid] = val;
// 其他 thread 寫入 s[] 不需 __syncthreads() 也可見 ← 錯誤假設

// Volta 以後：必須加 __syncwarp() 或 __syncthreads()
s[tid] = val;
__syncwarp();     // 確保同一 warp 內可見
```

```cpp
// 舊 Warp Vote（Pascal 以前）
unsigned mask = __ballot(1);            // 廢棄
// 新 Warp Vote（Volta 以後）
unsigned active = __activemask();
unsigned mask = __ballot_sync(0xFFFFFFFF, condition);  // 推薦
```

### CC 8.x（Ampere）

- **64 FP32**（8.0/8.7）/ **128 FP32**（8.6/8.9）
- **32 FP64**（8.0/8.7）/ **2 FP64**（8.6/8.9） ← GeForce RTX 3090 FP64 很弱
- **4 Tensor Cores（第三代/第四代）**
- Unified Data Cache：**192KB**（8.0/8.7）/ **128KB**（8.6/8.9）

| 型號 | CC | FP32 cores | FP64 cores | 備註 |
|------|----|-----------|-----------|------|
| A100 | 8.0 | 64×SM | 32×SM | HPC 旗艦 |
| A10/A16 | 8.6 | 128×SM | 2×SM | 推論用 |
| RTX 3090 | 8.6 | 128×SM | 2×SM | 消費級 |
| Jetson Orin | 8.7 | 64×SM | 32×SM | 嵌入式 |
| RTX 4090 | 8.9 | 128×SM | 2×SM | Ada Lovelace |

### CC 9.0（Hopper）

- **128 FP32** + 64 FP64 + 64 INT32
- **第四代 Tensor Cores**（FP8/FP16/BF16/TF32/INT8/FP64 + Sparse）
- Unified Data Cache：**256KB**（1.33× Ampere）
- **Thread Block Cluster** + **Distributed Shared Memory**
- **TMA（Tensor Memory Accelerator）** — 硬體非同步資料搬運
- Shared Memory 最大：**227KB/block**（需 `cudaFuncSetAttribute`）

## Shared Memory 設定（CC 7.x 以後）

超過 48KB 的 Shared Memory 需要**明確 opt-in**：

```cpp
// 動態宣告
__global__ void MyKernel() {
    extern __shared__ float buffer[];
    // ...
}

// Host 端設定（CC 7.x: 最大 96KB(Volta)/64KB(Turing)）
int maxbytes = 98304; // 96 KB for Volta
cudaFuncSetAttribute(MyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);
MyKernel<<<gridDim, blockDim, maxbytes>>>();
```

### 偏好 Shared Memory 比例（Carveout）

```cpp
// 偏好 50% 給 Shared Memory（其餘給 L1）
int carveout = 50;
cudaFuncSetAttribute(MyKernel,
    cudaFuncAttributePreferredSharedMemoryCarveout, carveout);

// 便利常數
// cudaSharedmemCarveoutDefault = -1
// cudaSharedmemCarveoutMaxL1   = 0    （最大 L1）
// cudaSharedmemCarveoutMaxShared = 100 （最大 Shared）
```

| 架構 | 預設 Shared | 可設定選項 |
|------|------------|-----------|
| Volta（7.0） | 動態 | 0,8,16,32,64,96 KB |
| Turing（7.5） | 動態 | 32,64 KB |
| Ampere A100（8.0） | 動態 | 0,8,16,32,64,100,132,164 KB |
| Ampere GA102（8.6） | 動態 | 0,8,16,32,64,100 KB |
| Hopper（9.0） | 動態 | 0,8,16,32,64,100,132,164,196,228 KB |

## 浮點數標準（IEEE 754 偏差）

CUDA GPU 遵循 IEEE 754-2008，但有以下例外：

- 無動態捨入模式設定（靜態由編譯旗標控制）
- NaN 操作結果 = `0x7fffffff`（靜默 NaN）
- FP32 Atomic Add（Global）：**強制 FTZ**（flush-to-zero）
- FP32 Atomic Add（Shared）：**支援 Denormal**
- 整數除以 0 → 未定義機器值（非例外）

預設 IEEE 合規設定：
```bash
nvcc -ftz=false -prec-div=true -prec-sqrt=true  # 預設
```

## Compute Capability #.#a 特殊功能

部分架構有 `#.#a` 子版本，包含**不保證向後相容**的高度特化功能：

- `compute_90a` → 包含 Hopper 全部功能（含 wgmma 等矩陣指令）
- `compute_90` → 標準 CC 9.0 功能集（排除 9.0a）

```bash
# 只用標準 9.0 功能
nvcc -arch=compute_90 -code=sm_90 kernel.cu

# 包含 Hopper 全部特化功能
nvcc -arch=compute_90a -code=sm_90a kernel.cu
```

## 相關筆記

- [[nvidia_gpu_SIMD_SIMT]] (硬體架構概念)
- [[CUDA_SIMT_執行模型與Coalesced_Memory_Access]]
- [[CUDA-Programming-Guide-07-CppLanguageExtensions]] (Tensor Core / warp intrinsics)
- [[CUDA-Programming-Guide-04-HardwareImplementation]] (SM 架構原理)
