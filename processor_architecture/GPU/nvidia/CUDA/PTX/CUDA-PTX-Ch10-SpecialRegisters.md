---
title: PTX ISA Ch10 - Special Registers
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#special-registers
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 預先定義的唯讀特殊暫存器（%tid、%ctaid、%laneid、%clock64、cluster 相關等）的語法、用途與限制。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - special-registers
  - threadIdx
  - cluster
---

# 第 10 章 Special Registers

> 官方章節：10. Special Registers（10.1 %tid … 10.33 %current_graph_exec）
> 相關：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]（`.sreg` 狀態空間）、[[CUDA-PTX-Ch09-InstructionSet]]（`mov`／`cvt`）、[[CUDA-PTX-Ch09-7-08-DataMovementConversion]]

- PTX 內建許多**預先定義、唯讀**的變數，視為特殊暫存器，只能透過 `mov` 或 `cvt` 讀取，狀態空間為 `.sreg`。
- 與 CUDA C++ 對應：`threadIdx` ↔ `%tid`、`blockDim` ↔ `%ntid`、`blockIdx` ↔ `%ctaid`、`gridDim` ↔ `%nctaid`、`warpSize` 固定為 32。
- 向量型暫存器（`%tid` 等）型別為 `.v4.u32`，未使用的維度為 0；第四個元素 `.w` 一律為 0。

```ptx
mov.u32 %r0, %tid.x;       // threadIdx.x
mov.u32 %r1, %ctaid.x;     // blockIdx.x
mov.u32 %r2, %ntid.x;      // blockDim.x
mad.lo.u32 %r3, %r1, %r2, %r0;   // 全域索引 = blockIdx.x*blockDim.x + threadIdx.x
```

## 暫存器一覽
| 章節 | 暫存器 | 用途 |
|------|--------|------|
| 10.1 | `%tid` | CTA 內的執行緒編號（x,y,z 向量） |
| 10.2 | `%ntid` | 每個 CTA 各維度的執行緒數 |
| 10.3 | `%laneid` | 執行緒在 warp 內的 lane 編號（0–31） |
| 10.4 | `%warpid` | warp 在 SM 內的編號（會隨排程改變，不保證穩定） |
| 10.5 | `%nwarpid` | SM 上最多可同時存在的 warp 數 |
| 10.6 | `%ctaid` | CTA 在 grid 內的編號 |
| 10.7 | `%nctaid` | grid 各維度的 CTA 數 |
| 10.8 | `%smid` | 目前所在的 SM 編號（不保證連續） |
| 10.9 | `%nsmid` | SM 識別碼的總數上限 |
| 10.10 | `%gridid` | grid 識別碼（每次啟動不同） |
| 10.11 | `%is_explicit_cluster` | 是否明確指定了 cluster 啟動（sm_90） |
| 10.12 | `%clusterid` | cluster 在 grid 內的編號 |
| 10.13 | `%nclusterid` | grid 內各維度的 cluster 數 |
| 10.14 | `%cluster_ctaid` | CTA 在 cluster 內的編號 |
| 10.15 | `%cluster_nctaid` | cluster 各維度的 CTA 數 |
| 10.16 | `%cluster_ctarank` | CTA 在 cluster 內攤平後的序號（rank） |
| 10.17 | `%cluster_nctarank` | cluster 內的 CTA 總數 |
| 10.18 | `%lanemask_eq` | 僅「自己 lane」位元為 1 的遮罩 |
| 10.19 | `%lanemask_le` | lane 編號 ≤ 自己的位元為 1 |
| 10.20 | `%lanemask_lt` | lane 編號 < 自己的位元為 1 |
| 10.21 | `%lanemask_ge` | lane 編號 ≥ 自己的位元為 1 |
| 10.22 | `%lanemask_gt` | lane 編號 > 自己的位元為 1 |
| 10.23 | `%clock, %clock_hi` | 32 位元週期計數器（%clock_hi 為高 32 位元） |
| 10.24 | `%clock64` | 64 位元週期計數器 |
| 10.25 | `%pm0..%pm7` | 32 位元效能監控計數器 |
| 10.26 | `%pm0_64..%pm7_64` | 64 位元效能監控計數器 |
| 10.27 | `%envreg<32>` | 驅動程式定義的唯讀暫存器 |
| 10.28 | `%globaltimer, %globaltimer_lo, %globaltimer_hi` | 全域計時器（奈秒級，供 %globaltimer_lo/hi 取低／高 32 位元） |
| 10.29 | `%reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2>` | 保留的 shared memory 範圍偏移（begin／end／cap／<2>） |
| 10.30 | `%total_smem_size` | kernel 每個 CTA 使用的 shared memory 總量（靜態＋動態） |
| 10.31 | `%aggr_smem_size` | 含系統保留的 shared memory 總量 |
| 10.32 | `%dynamic_smem_size` | 啟動 kernel 時動態配置的 shared memory 大小 |
| 10.33 | `%current_graph_exec` | 目前執行中的 CUDA device graph 識別碼 |

## 各暫存器細節（官方節錄）

### 10.1 `%tid`

- 用途：CTA 內的執行緒編號（x,y,z 向量）
- 官方摘要：Thread identifier within a CTA.
- 語法：

```ptx
.sreg .v4 .u32 %tid;                  // thread id vector
.sreg .u32 %tid.x, %tid.y, %tid.z;    // thread id components
```
- 說明（官方節錄）：A predefined, read-only, per-thread special register initialized with the thread identifier within the CTA. The %tid special register contains a 1D, 2D, or 3D vector to match the CTA shape; the %tid value in unused dimensions is 0. The fourth element is unused and always returns zero. The number of threads in each dimension are specified by the predefined special register %ntid. Every thread in the CTA has a unique %tid. %tid component values range from 0 through %ntid-1 in each CTA dimension. %tid.y == %tid.z == 0 in 1D CTAs. %tid.z == 0 in 2D CTAs. It is guaranteed that:
```ptx
0  <=  %tid.x <  %ntid.x
0  <=  %tid.y <  %ntid.y
0  <=  %tid.z <  %ntid.z
```
- PTX ISA 版本：Introduced in PTX ISA version 1.0 with type .v4.u16. Redefined as type .v4.u32 in PTX ISA version 2.0. For compatibility with legacy PTX code, 16-bit mov and cvt instructions may be used to read the lower 16-bits of each component of %tid.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32      %r1,%tid.x;  // move tid.x to %rh

// legacy code accessing 16-bit components of %tid
mov.u16      %rh,%tid.x;
cvt.u32.u16  %r2,%tid.z;  // zero-extend tid.z to %r2
```

### 10.2 `%ntid`

- 用途：每個 CTA 各維度的執行緒數
- 官方摘要：Number of thread IDs per CTA.
- 語法：

```ptx
.sreg .v4 .u32 %ntid;                   // CTA shape vector
.sreg .u32 %ntid.x, %ntid.y, %ntid.z;   // CTA dimensions
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the number of thread ids in each CTA dimension. The %ntid special register contains a 3D CTA shape vector that holds the CTA dimensions. CTA dimensions are non-zero; the fourth element is unused and always returns zero. The total number of threads in a CTA is (%ntid.x * %ntid.y * %ntid.z). Maximum values of %ntid.{x,y,z} are as follows:
```ptx
%ntid.y == %ntid.z == 1 in 1D CTAs.
%ntid.z ==1 in 2D CTAs.
```
| .target architecture | %ntid.x | %ntid.y | %ntid.z |
|---|---|---|---|
| sm_1x | 512 | 512 | 64 |
| sm_20, sm_3x, sm_5x, sm_6x, sm_7x, sm_8x, sm_9x | 1024 | 1024 | 64 |
- PTX ISA 版本：Introduced in PTX ISA version 1.0 with type .v4.u16. Redefined as type .v4.u32 in PTX ISA version 2.0. For compatibility with legacy PTX code, 16-bit mov and cvt instructions may be used to read the lower 16-bits of each component of %ntid.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
// compute unified thread id for 2D CTA
mov.u32  %r0,%tid.x;
mov.u32  %h1,%tid.y;
mov.u32  %h2,%ntid.x;
mad.u32  %r0,%h1,%h2,%r0;

mov.u16  %rh,%ntid.x;      // legacy code
```

### 10.3 `%laneid`

- 用途：執行緒在 warp 內的 lane 編號（0–31）
- 官方摘要：Lane Identifier.
- 語法：

```ptx
.sreg .u32 %laneid;
```
- 說明（官方節錄）：A predefined, read-only special register that returns the thread’s lane within the warp. The lane identifier ranges from zero to WARP_SZ-1.
- PTX ISA 版本：Introduced in PTX ISA version 1.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32  %r, %laneid;
```

### 10.4 `%warpid`

- 用途：warp 在 SM 內的編號（會隨排程改變，不保證穩定）
- 官方摘要：Warp identifier.
- 語法：

```ptx
.sreg .u32 %warpid;
```
- 說明（官方節錄）：A predefined, read-only special register that returns the thread’s warp identifier. The warp identifier provides a unique warp number within a CTA but not across CTAs within a grid. The warp identifier will be the same for all threads within a single warp. Note that %warpid is volatile and returns the location of a thread at the moment when read, but its value may change during execution, e.g., due to rescheduling of threads following preemption. For this reason, %ctaid and %tid should be used to compute a virtual warp index if such a value is needed in kernel code; %warpid is intended mainly to enable profiling and diagnostic code to sample and log information such as work place mapping and…
- PTX ISA 版本：Introduced in PTX ISA version 1.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32  %r, %warpid;
```

### 10.5 `%nwarpid`

- 用途：SM 上最多可同時存在的 warp 數
- 官方摘要：Number of warp identifiers.
- 語法：

```ptx
.sreg .u32 %nwarpid;
```
- 說明（官方節錄）：A predefined, read-only special register that returns the maximum number of warp identifiers.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%nwarpid requires sm_20 or higher.
- 範例：

```ptx
mov.u32  %r, %nwarpid;
```

### 10.6 `%ctaid`

- 用途：CTA 在 grid 內的編號
- 官方摘要：CTA identifier within a grid.
- 語法：

```ptx
.sreg .v4 .u32 %ctaid;                      // CTA id vector
.sreg .u32 %ctaid.x, %ctaid.y, %ctaid.z;    // CTA id components
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the CTA identifier within the CTA grid. The %ctaid special register contains a 1D, 2D, or 3D vector, depending on the shape and rank of the CTA grid. The fourth element is unused and always returns zero. It is guaranteed that:
```ptx
0  <=  %ctaid.x <  %nctaid.x
0  <=  %ctaid.y <  %nctaid.y
0  <=  %ctaid.z <  %nctaid.z
```
- PTX ISA 版本：Introduced in PTX ISA version 1.0 with type .v4.u16. Redefined as type .v4.u32 in PTX ISA version 2.0. For compatibility with legacy PTX code, 16-bit mov and cvt instructions may be used to read the lower 16-bits of each component of %ctaid.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32  %r0,%ctaid.x;
mov.u16  %rh,%ctaid.y;   // legacy code
```

### 10.7 `%nctaid`

- 用途：grid 各維度的 CTA 數
- 官方摘要：Number of CTA ids per grid.
- 語法：

```ptx
.sreg .v4 .u32 %nctaid                      // Grid shape vector
.sreg .u32 %nctaid.x,%nctaid.y,%nctaid.z;   // Grid dimensions
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the number of CTAs in each grid dimension. The %nctaid special register contains a 3D grid shape vector, with each element having a value of at least 1. The fourth element is unused and always returns zero. Maximum values of %nctaid.{x,y,z} are as follows:
| .target architecture | %nctaid.x | %nctaid.y | %nctaid.z |
|---|---|---|---|
| sm_1x, sm_20 | 65535 | 65535 | 65535 |
| sm_3x, sm_5x, sm_6x, sm_7x, sm_8x, sm_9x | 231 -1 | 65535 | 65535 |
- PTX ISA 版本：Introduced in PTX ISA version 1.0 with type .v4.u16. Redefined as type .v4.u32 in PTX ISA version 2.0. For compatibility with legacy PTX code, 16-bit mov and cvt instructions may be used to read the lower 16-bits of each component of %nctaid.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32  %r0,%nctaid.x;
mov.u16  %rh,%nctaid.x;     // legacy code
```

### 10.8 `%smid`

- 用途：目前所在的 SM 編號（不保證連續）
- 官方摘要：SM identifier.
- 語法：

```ptx
.sreg .u32 %smid;
```
- 說明（官方節錄）：A predefined, read-only special register that returns the processor (SM) identifier on which a particular thread is executing. The SM identifier ranges from 0 to %nsmid-1. The SM identifier numbering is not guaranteed to be contiguous.
- 備註（官方節錄）：Note that %smid is volatile and returns the location of a thread at the moment when read, but its value may change during execution, e.g. due to rescheduling of threads following preemption. %smid is intended mainly to enable profiling and diagnostic code to sample and log information such as work place mapping and load distribution.
- PTX ISA 版本：Introduced in PTX ISA version 1.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u32  %r, %smid;
```

### 10.9 `%nsmid`

- 用途：SM 識別碼的總數上限
- 官方摘要：Number of SM identifiers.
- 語法：

```ptx
.sreg .u32 %nsmid;
```
- 說明（官方節錄）：A predefined, read-only special register that returns the maximum number of SM identifiers. The SM identifier numbering is not guaranteed to be contiguous, so %nsmid may be larger than the physical number of SMs in the device.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%nsmid requires sm_20 or higher.
- 範例：

```ptx
mov.u32  %r, %nsmid;
```

### 10.10 `%gridid`

- 用途：grid 識別碼（每次啟動不同）
- 官方摘要：Grid identifier.
- 語法：

```ptx
.sreg .u64 %gridid;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the per-grid temporal grid identifier. The %gridid is used by debuggers to distinguish CTAs and clusters within concurrent (small) grids. During execution, repeated launches of programs may occur, where each launch starts a grid-of-CTAs. This variable provides the temporal grid launch number for this context. For sm_1x targets, %gridid is limited to the range [0..216-1]. For sm_20, %gridid is limited to the range [0..232-1]. sm_30 supports the entire 64-bit range.
- PTX ISA 版本：Introduced in PTX ISA version 1.0 as type .u16. Redefined as type .u32 in PTX ISA version 1.3. Redefined as type .u64 in PTX ISA version 3.0. For compatibility with legacy PTX code, 16-bit and 32-bit mov and cvt instructions may be used to read the lower 16-bits or 32-bits of each component of %gridid.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.u64  %s, %gridid;  // 64-bit read of %gridid
mov.u32  %r, %gridid;  // legacy code with 32-bit %gridid
```

### 10.11 `%is_explicit_cluster`

- 用途：是否明確指定了 cluster 啟動（sm_90）
- 官方摘要：Checks if user has explicitly specified cluster launch.
- 語法：

```ptx
.sreg .pred %is_explicit_cluster;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the predicate value of whether the cluster launch is explicitly specified by user.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .pred p;

mov.pred  p, %is_explicit_cluster;
```

### 10.12 `%clusterid`

- 用途：cluster 在 grid 內的編號
- 官方摘要：Cluster identifier within a grid.
- 語法：

```ptx
.sreg .v4 .u32 %clusterid;
.sreg .u32 %clusterid.x, %clusterid.y, %clusterid.z;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the cluster identifier in a grid in each dimension. Each cluster in a grid has a unique identifier. The %clusterid special register contains a 1D, 2D, or 3D vector, depending upon the shape and rank of the cluster. The fourth element is unused and always returns zero. It is guaranteed that:
```ptx
0  <=  %clusterid.x <  %nclusterid.x
0  <=  %clusterid.y <  %nclusterid.y
0  <=  %clusterid.z <  %nclusterid.z
```
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32     %r0, %clusterid.x;
mov.u32     %r1, %clusterid.z;
mov.v4.u32  %rx, %clusterid;
```

### 10.13 `%nclusterid`

- 用途：grid 內各維度的 cluster 數
- 官方摘要：Number of cluster identifiers per grid.
- 語法：

```ptx
.sreg .v4 .u32 %nclusterid;
.sreg .u32 %nclusterid.x, %nclusterid.y, %nclusterid.z;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the number of clusters in each grid dimension. The %nclusterid special register contains a 3D grid shape vector that holds the grid dimensions in terms of clusters. The fourth element is unused and always returns zero. Refer to the Cuda Programming Guide for details on the maximum values of %nclusterid.{x,y,z}.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32     %r0, %nclusterid.x;
mov.u32     %r1, %nclusterid.z;
mov.v4.u32  %rx, %nclusterid;
```

### 10.14 `%cluster_ctaid`

- 用途：CTA 在 cluster 內的編號
- 官方摘要：CTA identifier within a cluster.
- 語法：

```ptx
.sreg .v4 .u32 %cluster_ctaid;
.sreg .u32 %cluster_ctaid.x, %cluster_ctaid.y, %cluster_ctaid.z;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the CTA identifier in a cluster in each dimension. Each CTA in a cluster has a unique CTA identifier. The %cluster_ctaid special register contains a 1D, 2D, or 3D vector, depending upon the shape of the cluster. The fourth element is unused and always returns zero. It is guaranteed that:
```ptx
0  <=  %cluster_ctaid.x <  %cluster_nctaid.x
0  <=  %cluster_ctaid.y <  %cluster_nctaid.y
0  <=  %cluster_ctaid.z <  %cluster_nctaid.z
```
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32     %r0, %cluster_ctaid.x;
mov.u32     %r1, %cluster_ctaid.z;
mov.v4.u32  %rx, %cluster_ctaid;
```

### 10.15 `%cluster_nctaid`

- 用途：cluster 各維度的 CTA 數
- 官方摘要：Number of CTA identifiers per cluster.
- 語法：

```ptx
.sreg .v4 .u32 %cluster_nctaid;
.sreg .u32 %cluster_nctaid.x, %cluster_nctaid.y, %cluster_nctaid.z;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the number of CTAs in a cluster in each dimension. The %cluster_nctaid special register contains a 3D grid shape vector that holds the cluster dimensions in terms of CTAs. The fourth element is unused and always returns zero. Refer to the Cuda Programming Guide for details on the maximum values of %cluster_nctaid.{x,y,z}.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32     %r0, %cluster_nctaid.x;
mov.u32     %r1, %cluster_nctaid.z;
mov.v4.u32  %rx, %cluster_nctaid;
```

### 10.16 `%cluster_ctarank`

- 用途：CTA 在 cluster 內攤平後的序號（rank）
- 官方摘要：CTA identifier in a cluster across all dimensions.
- 語法：

```ptx
.sreg .u32 %cluster_ctarank;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the CTA rank within a cluster across all dimensions. It is guaranteed that:
```ptx
0  <=  %cluster_ctarank <  %cluster_nctarank
```
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r;

mov.u32  %r, %cluster_ctarank;
```

### 10.17 `%cluster_nctarank`

- 用途：cluster 內的 CTA 總數
- 官方摘要：Number of CTA identifiers in a cluster across all dimensions.
- 語法：

```ptx
.sreg .u32 %cluster_nctarank;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the nunber of CTAs within a cluster across all dimensions.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 %r;

mov.u32  %r, %cluster_nctarank;
```

### 10.18 `%lanemask_eq`

- 用途：僅「自己 lane」位元為 1 的遮罩
- 官方摘要：32-bit mask with bit set in position equal to the thread’s lane number in the warp.
- 語法：

```ptx
.sreg .u32 %lanemask_eq;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with a 32-bit mask with a bit set in the position equal to the thread’s lane number in the warp.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%lanemask_eq requires sm_20 or higher.
- 範例：

```ptx
mov.u32     %r, %lanemask_eq;
```

### 10.19 `%lanemask_le`

- 用途：lane 編號 ≤ 自己的位元為 1
- 官方摘要：32-bit mask with bits set in positions less than or equal to the thread’s lane number in the warp.
- 語法：

```ptx
.sreg .u32 %lanemask_le;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with a 32-bit mask with bits set in positions less than or equal to the thread’s lane number in the warp.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%lanemask_le requires sm_20 or higher.
- 範例：

```ptx
mov.u32     %r, %lanemask_le
```

### 10.20 `%lanemask_lt`

- 用途：lane 編號 < 自己的位元為 1
- 官方摘要：32-bit mask with bits set in positions less than the thread’s lane number in the warp.
- 語法：

```ptx
.sreg .u32 %lanemask_lt;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with a 32-bit mask with bits set in positions less than the thread’s lane number in the warp.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%lanemask_lt requires sm_20 or higher.
- 範例：

```ptx
mov.u32     %r, %lanemask_lt;
```

### 10.21 `%lanemask_ge`

- 用途：lane 編號 ≥ 自己的位元為 1
- 官方摘要：32-bit mask with bits set in positions greater than or equal to the thread’s lane number in the warp.
- 語法：

```ptx
.sreg .u32 %lanemask_ge;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with a 32-bit mask with bits set in positions greater than or equal to the thread’s lane number in the warp.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%lanemask_ge requires sm_20 or higher.
- 範例：

```ptx
mov.u32     %r, %lanemask_ge;
```

### 10.22 `%lanemask_gt`

- 用途：lane 編號 > 自己的位元為 1
- 官方摘要：32-bit mask with bits set in positions greater than the thread’s lane number in the warp.
- 語法：

```ptx
.sreg .u32 %lanemask_gt;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with a 32-bit mask with bits set in positions greater than the thread’s lane number in the warp.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%lanemask_gt requires sm_20 or higher.
- 範例：

```ptx
mov.u32     %r, %lanemask_gt;
```

### 10.23 `%clock, %clock_hi`

- 用途：32 位元週期計數器（%clock_hi 為高 32 位元）
- 官方摘要：A predefined, read-only 32-bit unsigned cycle counter. The upper 32-bits of %clock64 special register.
- 語法：

```ptx
.sreg .u32 %clock;
.sreg .u32 %clock_hi;
```
- 說明（官方節錄）：Special register %clock and %clock_hi are unsigned 32-bit read-only cycle counters that wrap silently.
- PTX ISA 版本：%clock introduced in PTX ISA version 1.0. %clock_hi introduced in PTX ISA version 5.0.
- 目標架構：%clock supported on all target architectures. %clock_hi requires sm_20 or higher.
- 範例：

```ptx
mov.u32 r1,%clock;
mov.u32 r2, %clock_hi;
```

### 10.24 `%clock64`

- 用途：64 位元週期計數器
- 官方摘要：A predefined, read-only 64-bit unsigned cycle counter.
- 語法：

```ptx
.sreg .u64 %clock64;
```
- 說明（官方節錄）：Special register %clock64 is an unsigned 64-bit read-only cycle counter that wraps silently.
- 備註（官方節錄）：The lower 32-bits of %clock64 are identical to %clock. The upper 32-bits of %clock64 are identical to %clock_hi.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：%clock64 requires sm_20 or higher.
- 範例：

```ptx
mov.u64  r1,%clock64;
```

### 10.25 `%pm0..%pm7`

- 用途：32 位元效能監控計數器
- 官方摘要：Performance monitoring counters.
- 語法：

```ptx
.sreg .u32 %pm<8>;
```
- 說明（官方節錄）：Special registers %pm0..%pm7 are unsigned 32-bit read-only performance monitor counters. Their behavior is currently undefined.
- PTX ISA 版本：%pm0..%pm3 introduced in PTX ISA version 1.3. %pm4..%pm7 introduced in PTX ISA version 3.0.
- 目標架構：%pm0..%pm3 supported on all target architectures. %pm4..%pm7 require sm_20 or higher.
- 範例：

```ptx
mov.u32  r1,%pm0;
mov.u32  r1,%pm7;
```

### 10.26 `%pm0_64..%pm7_64`

- 用途：64 位元效能監控計數器
- 官方摘要：64 bit Performance monitoring counters.
- 語法：

```ptx
.sreg .u64 %pm0_64;
.sreg .u64 %pm1_64;
.sreg .u64 %pm2_64;
.sreg .u64 %pm3_64;
.sreg .u64 %pm4_64;
.sreg .u64 %pm5_64;
.sreg .u64 %pm6_64;
.sreg .u64 %pm7_64;
```
- 說明（官方節錄）：Special registers %pm0_64..%pm7_64 are unsigned 64-bit read-only performance monitor counters. Their behavior is currently undefined.
- 備註（官方節錄）：The lower 32bits of %pm0_64..%pm7_64 are identical to %pm0..%pm7.
- PTX ISA 版本：%pm0_64..%pm7_64 introduced in PTX ISA version 4.0.
- 目標架構：%pm0_64..%pm7_64 require sm_50 or higher.
- 範例：

```ptx
mov.u32  r1,%pm0_64;
mov.u32  r1,%pm7_64;
```

### 10.27 `%envreg<32>`

- 用途：驅動程式定義的唯讀暫存器
- 官方摘要：Driver-defined read-only registers.
- 語法：

```ptx
.sreg .b32 %envreg<32>;
```
- 說明（官方節錄）：A set of 32 pre-defined read-only registers used to capture execution environment of PTX program outside of PTX virtual machine. These registers are initialized by the driver prior to kernel launch and can contain cta-wide or grid-wide values. Precise semantics of these registers is defined in the driver documentation.
- PTX ISA 版本：Introduced in PTX ISA version 2.1.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mov.b32      %r1,%envreg0;  // move envreg0 to %r1
```

### 10.28 `%globaltimer, %globaltimer_lo, %globaltimer_hi`

- 用途：全域計時器（奈秒級，供 %globaltimer_lo/hi 取低／高 32 位元）
- 官方摘要：A predefined, 64-bit global nanosecond timer. The lower 32-bits of %globaltimer. The upper 32-bits of %globaltimer.
- 語法：

```ptx
.sreg .u64 %globaltimer;
.sreg .u32 %globaltimer_lo, %globaltimer_hi;
```
- 說明（官方節錄）：Special registers intended for use by NVIDIA tools. The behavior is target-specific and may change or be removed in future GPUs. When JIT-compiled to other targets, the value of these registers is unspecified.
- PTX ISA 版本：Introduced in PTX ISA version 3.1.
- 目標架構：Requires target sm_30 or higher.
- 範例：

```ptx
mov.u64  r1,%globaltimer;
```

### 10.29 `%reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2>`

- 用途：保留的 shared memory 範圍偏移（begin／end／cap／<2>）
- 官方摘要：%reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2> Start of the reserved shared memory region. End of the reserved shared memory region. Total size of the reserved shared memory region. Offsets in the reserved shared memory region.
- 語法：

```ptx
.sreg .b32 %reserved_smem_offset_begin;
.sreg .b32 %reserved_smem_offset_end;
.sreg .b32 %reserved_smem_offset_cap;
.sreg .b32 %reserved_smem_offset_<2>;
```
- 說明（官方節錄）：These are predefined, read-only special registers containing information about the shared memory region which is reserved for the NVIDIA system software use. This region of shared memory is not available to users, and accessing this region from user code results in undefined behavior. Refer to CUDA Programming Guide for details.
- PTX ISA 版本：Introduced in PTX ISA version 7.6.
- 目標架構：Require sm_80 or higher.
- 範例：

```ptx
.reg .b32 %reg_begin, %reg_end, %reg_cap, %reg_offset0, %reg_offset1;

mov.b32 %reg_begin,   %reserved_smem_offset_begin;
mov.b32 %reg_end,     %reserved_smem_offset_end;
mov.b32 %reg_cap,     %reserved_smem_offset_cap;
mov.b32 %reg_offset0, %reserved_smem_offset_0;
mov.b32 %reg_offset1, %reserved_smem_offset_1;
```

### 10.30 `%total_smem_size`

- 用途：kernel 每個 CTA 使用的 shared memory 總量（靜態＋動態）
- 官方摘要：Total size of shared memory used by a CTA of a kernel.
- 語法：

```ptx
.sreg .u32 %total_smem_size;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with total size of shared memory allocated (statically and dynamically, excluding the shared memory reserved for the NVIDIA system software use) for the CTA of a kernel at launch time. Size is returned in multiples of shared memory allocation unit size supported by target architecture. Allocation unit values are as follows:
| Target architecture | Shared memory allocation unit size |
|---|---|
| sm_2x | 128 bytes |
| sm_3x, sm_5x, sm_6x, sm_7x | 256 bytes |
| sm_8x, sm_9x | 128 bytes |
- PTX ISA 版本：Introduced in PTX ISA version 4.1.
- 目標架構：Requires sm_20 or higher.
- 範例：

```ptx
mov.u32  %r, %total_smem_size;
```

### 10.31 `%aggr_smem_size`

- 用途：含系統保留的 shared memory 總量
- 官方摘要：Total size of shared memory used by a CTA of a kernel.
- 語法：

```ptx
.sreg .u32 %aggr_smem_size;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with total aggregated size of shared memory consisting of the size of user shared memory allocated (statically and dynamically) at launch time and the size of shared memory region which is reserved for the NVIDIA system software use.
- PTX ISA 版本：Introduced in PTX ISA version 8.1.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
mov.u32  %r, %aggr_smem_size;
```

### 10.32 `%dynamic_smem_size`

- 用途：啟動 kernel 時動態配置的 shared memory 大小
- 官方摘要：Size of shared memory allocated dynamically at kernel launch.
- 語法：

```ptx
.sreg .u32 %dynamic_smem_size;
```
- 說明（官方節錄）：Size of shared memory allocated dynamically at kernel launch. A predefined, read-only special register initialized with size of shared memory allocated dynamically for the CTA of a kernel at launch time.
- PTX ISA 版本：Introduced in PTX ISA version 4.1.
- 目標架構：Requires sm_20 or higher.
- 範例：

```ptx
mov.u32  %r, %dynamic_smem_size;
```

### 10.33 `%current_graph_exec`

- 用途：目前執行中的 CUDA device graph 識別碼
- 官方摘要：An Identifier for currently executing CUDA device graph.
- 語法：

```ptx
.sreg .u64 %current_graph_exec;
```
- 說明（官方節錄）：A predefined, read-only special register initialized with the identifier referring to the CUDA device graph being currently executed. This register is 0 if the executing kernel is not part of a CUDA device graph. Refer to the CUDA Programming Guide for more details on CUDA device graphs.
- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_50 or higher.
- 範例：

```ptx
mov.u64  r1, %current_graph_exec;
```

---
上一章：[[CUDA-PTX-Ch09-InstructionSet]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch11-Directives]]
