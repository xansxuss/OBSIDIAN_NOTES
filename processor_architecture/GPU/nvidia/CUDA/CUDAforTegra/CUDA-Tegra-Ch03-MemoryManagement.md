---
title: CUDA for Tegra Ch03 - Memory Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#memory-management
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: Tegra 的共享 SoC DRAM、各記憶體型別的快取行為、I/O coherency 與 iGPU 可配置記憶體估算。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - Tegra
  - memory
  - io-coherency
  - unified-memory
  - nvidia
---

# 第 3 章 Memory Management

> 官方章節：3. Memory Management（3.1 I/O Coherency、3.2 Estimating Total Allocatable Device Memory on an Integrated GPU Device）
> 相關：[[CUDA-Tegra-Ch04-PortingConsiderations]]

## 3 Tegra 記憶體系統
- Tegra 上 **CPU（Host）與 iGPU 共用 SoC DRAM**。dGPU（有自己的 DRAM）可經 PCIe 或 NVLink 接到 Tegra，**目前僅 NVIDIA DRIVE 平台支援**。
- 在 Tegra 上 device／host／unified memory 都配置在**同一塊實體 DRAM**，所以可避免重複配置與資料搬移。
- 快取行為與 x86＋dGPU 不同（官方 Table 1）：

| 記憶體型別 | CPU | iGPU | Tegra 連接的 dGPU |
|-----------|-----|------|------------------|
| Device memory | 無法直接存取 | Cached | Cached |
| Pageable host memory | Cached | 無法直接存取 | 無法直接存取 |
| Pinned host memory | CC < 7.2：Uncached；CC ≥ 7.2：Cached | Uncached | Uncached |
| Unified memory | Cached | Cached | 不支援 |

## 3.1 I/O Coherency
- **I/O coherency（單向一致性）**：GPU 等 I/O 裝置能讀到 CPU 快取中最新的內容，CPU 不必再做快取維護；但**因為是單向**，GPU 端仍需做自己的 cache 維護（使用 managed／interop memory 時由 CUDA driver 內部處理）。
- 自 **Xavier SoC** 起支援，應用程式通常不改程式碼就能受益。
- 依賴 I/O coherency 的功能：
  - `cudaHostRegister()` / `cuMemHostRegister()` 只在 I/O coherent 平台支援，可用 `cudaDevAttrHostRegisterSupported`（`CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED`）查詢。
  - 以 `cudaMallocHost()` / `cuMemHostAlloc()` / `cuMemAllocHost()` 配置的 pinned memory，**CPU 快取只在 I/O coherent 平台啟用**。

## 3.2 估算 iGPU 可配置的 device memory
- `cudaMemGetInfo()` 回傳的是「某一刻的 free/total 快照」，且**不計入 SWAP**，所以在 iGPU 上可能**低估**實際可配置量（CPU 可把頁面換到 swap 以騰出 DRAM）。
- **Linux／Android** 估算（官方公式）：
  - Host 已配置 = 已用實體記憶體 − device 已配置
  - 若 Host 已配置 < 空閒 swap：可配置 device 記憶體 = 實體總量 − device 已配置
  - 若 Host 已配置 > 空閒 swap：可配置 device 記憶體 = 實體總量 − (Host 已配置 − 空閒 swap)
- 數值來源：
  - device 已配置：`/proc/meminfo` 的 `NvMapMemUsed`，或 `/sys/kernel/debug/nvmap/iovmm/clients` 的 total
  - 已用實體記憶體：`free -m` 的 Mem 列 used（或 `MemTotal − MemFree`）
  - 實體總量：`MemTotal`；空閒 swap：`free -m` 的 Swap 列 free（或 `SwapFree`）
- **QNX**：沒有 swap，所以 `cudaMemGetInfo().free` 即為合理估計。

---
上一章：[[CUDA-Tegra-Ch02-Overview]]｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch04-PortingConsiderations]]
