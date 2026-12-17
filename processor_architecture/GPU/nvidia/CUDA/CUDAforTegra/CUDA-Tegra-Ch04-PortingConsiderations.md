---
title: CUDA for Tegra Ch04 - Porting Considerations
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#porting-considerations
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 從 x86＋dGPU 移植到 Tegra：記憶體型別選擇、pinned／unified memory 用法、GPU 與同步機制選擇、不支援的功能。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - Tegra
  - porting
  - pinned-memory
  - unified-memory
  - nvidia
---

# 第 4 章 Porting Considerations

> 官方章節：4. Porting Considerations（4.1 Memory Selection、4.2 Pinned Memory、4.3 Effective Usage of Unified Memory on Tegra、4.4 GPU Selection、4.5 Synchronization Mechanism Selection、4.6 CUDA Features Not Supported on Tegra）
> 相關：[[CUDA-Tegra-Ch03-MemoryManagement]]、[[CUDA-BestPractices-16-PreparingForDeployment]]

## 4.1 Memory Selection
各記憶體型別都在同一塊 DRAM，但存取／快取行為不同（見 [[CUDA-Tegra-Ch03-MemoryManagement]] Table 1），要依用途選：

| 型別 | 建議用途 |
|------|----------|
| Device memory | 只給 iGPU 用的緩衝（例如多 kernel 流程中的中間結果） |
| Pageable host memory | 只給 CPU 用的緩衝 |
| Pinned memory | 小緩衝（快取效益可忽略、也沒有 unified memory 的額外負擔）；大緩衝但 iGPU 存取不利於快取（例如只讀一次且 coalesced）時也適合 |
| Unified memory | iGPU 與 CPU 都頻繁存取的大緩衝，且 iGPU 存取會重複（重複存取可抵銷 cache 維護成本） |

- CC ≥ 7.2 的 Tegra 有 I/O coherency：pinned memory 在 CPU 端有快取，CPU 存取速度和 pageable 差不多；CC < 7.2 則 pinned memory 不在 CPU 快取，CPU 存取較慢。
- CC < 7.2 且 CPU/iGPU 都頻繁存取、iGPU 存取不重複的大緩衝：**unified memory 仍優於 pinned memory**（因為 pinned 兩邊都不快取）。
- Unified memory 在 Tegra 的 kernel 啟動、同步、prefetch hint 時要做額外一致性／快取維護；CC < 7.2 的負擔略高。
- **注意**：Unified memory 靠 driver 與系統軟體維持一致性，屬軟體管理、**非決定性**，在 safety 情境不建議，建議用 zero-copy（pinned）。
- 實務：要實測 unified memory 開銷、pinned 快取未命中與 device 搬移成本，再決定。

## 4.2 Pinned Memory
- 在 x86＋dGPU 上用 pinned memory 縮短傳輸、與 kernel 重疊；但在**沒有 I/O coherency 的 Tegra**，對 pinned memory 重複存取會嚴重變慢（CPU 不快取）。
- 官方範例：影像經過 k1、k2、k3 三個 kernel。x86 版本用 `cudaMallocHost` + `cudaMemcpy`；移植到 Tegra 後改成：
  - 輸入／輸出（CPU 也要用）→ `cudaMallocManaged`
  - 中間緩衝（CPU 不需要）→ `cudaMalloc`
  - 省掉兩次 `cudaMemcpy`，並用 `cudaStreamAttachMemAsync` 做 prefetch hint
  - 若 `readImage()` 耗時遠大於 kernel 時間 → 建議改 unified memory；否則比較 pinned 與 unified 後再決定。

```cpp
// Tegra 移植版（官方範例節錄；原文 cudaMallocHost/Managed 的第一參數漏了 &，此處已更正）
int *h_a, *d_b, *d_c, *h_d;
size_t sz = 1024 * 1024 * sizeof(int);
cudaMallocManaged(&h_a, sz, cudaMemAttachHost);   // 輸入：先掛在 CPU 端
cudaMallocManaged(&h_d, sz);                      // 輸出
cudaMalloc(&d_b, sz);                             // 中間結果：只有 iGPU 用
cudaMalloc(&d_c, sz);
readImage(h_a);                                   // CPU 填資料
cudaStreamAttachMemAsync(NULL, h_a, 0, cudaMemAttachGlobal); // prefetch 到 GPU
k1<<<..>>>(h_a, d_b);  k2<<<..>>>(d_b, d_c);  k3<<<..>>>(d_c, h_d);
cudaStreamAttachMemAsync(NULL, h_d, 0, cudaMemAttachHost);   // prefetch 回 CPU
cudaStreamSynchronize(NULL);
UseImageonCPU(h_d);
```
> 英文用語提醒：原文 `Intialize`、`obejct` 為拼字錯誤，正確為 `Initialize`、`object`。

- **`cudaHostRegister()`**：CC < 7.2（無 I/O coherency）不支援，改用 `cudaMallocHost()` / `cudaHostAlloc()`。
- **GNU atomic 操作**：Tegra CPU 不支援對 uncached 記憶體做 GNU atomic；CC < 7.2 的 pinned memory 不快取，所以不能對它做 GNU atomic。

## 4.3 Effective Usage of Unified Memory on Tegra
- Unified memory 在 kernel 啟動、同步、prefetch hint 時的一致性／快取維護是與其他 GPU 工作**同步**執行，可能造成延遲不可預期。
- 用 **`cudaStreamAttachMemAsync()`** 提供 prefetch hint，driver 可據此最佳化。prefetch 行為（官方 Table 2）：

| 前一個旗標 | 目前旗標 | 行為 |
|-----------|----------|------|
| Global / Single | Host | prefetch 到 CPU |
| Host | Global / Single | prefetch 到 GPU |
| Global | Single | 不 prefetch 到 GPU |
| Single | Global | 不 prefetch 到 GPU |

- **Tegra 不支援 `cudaMemPrefetchAsync()`**（Programming Guide 的效能調校手法在此不可用）。
- QNX 的系統軟體限制使 UVM 最佳化不完整，在 QNX 上用 `cudaStreamAttachMemAsync()` 當 prefetch hint 沒有效益。
- 矩陣乘範例：`p`、`q` 先 `cudaMemAttachHost` 配置並在 CPU 初始化 → attach 到 global（prefetch 到 GPU）→ 跑 kernel → 把 `r` attach 回 host → `cudaStreamSynchronize`。
- 可在 kernel 後多加一次 `cudaStreamSynchronize(NULL)`，避免 callback thread 造成 `cudaStreamAttachMemAsync()` 行為不可預期。

## 4.4 GPU Selection
- 有 dGPU 的 Tegra 系統上，要選 iGPU 還是 dGPU 跑，影響效能。考量：**kernel 執行時間、資料傳輸時間、資料位置（locality）、延遲**。
- 跑在 dGPU 需在 SoC 與 dGPU 間傳資料；跑 iGPU 則可省掉。

## 4.5 Synchronization Mechanism Selection
- 用 `cudaSetDeviceFlags` 控制 CPU 執行緒的同步行為。
- CUDA 10.1 以前，iGPU 預設為 `cudaDeviceBlockingSync`（阻塞 CPU 執行緒，省電，適合有功耗限制的平台）；要低延遲需手動設 `cudaDeviceScheduleSpin`。
- **CUDA 10.1 起**，各平台自動採用對該平台最佳的預設旗標。

## 4.6 CUDA Features Not Supported on Tegra
核心功能都支援，例外如下：
- `cudaHostRegister()`：**QNX 不支援**；Linux 上 CC ≥ 7.2 才支援。
- CC < 7.2 不支援 **system-wide atomics**。
- dGPU 接在 Tegra 上時**不支援 unified memory**。
- 不支援 `cudaMemPrefetchAsync()`（iGPU 尚未支援並行存取的 unified memory）。
- **不支援 NVML**；改用 `tegrastats` 監看資源。
- CUDA 11.5 起，L4T／嵌入式 Linux Tegra（CC ≥ 7.x）只支援 **events 共享的 IPC API**，不支援記憶體共享 IPC；跨行程溝通可用 EGLStream、NvSci 或 `cuMemExportToShareableHandle()` / `cuMemImportFromShareableHandle()`。
- **RDMA** 僅在跑 L4T 或 embedded-linux 的 Tegra 支援。
- **JIT 編譯**（PTX-JIT、NVRTC JIT）會佔用大量 CPU 與頻寬，**不建議用於確定性嵌入式應用**，safety context 下不支援。建議直接為目標 GPU 編譯，例如 SM 8.7：
  ```bash
  nvcc --generate-code arch=compute_87,code=sm_87 ...
  ```
  （參見 [[CUDA-NVCC-Ch05-GPUCompilation]]、[[CUDA-NVRTC-Ch01-Introduction]]）
- 不支援：**MPS**、**P2P**、**nvGRAPH**；**cuSOLVER** 在 QNX 不支援；**CUB** 在 Tegra 為實驗性。

---
上一章：[[CUDA-Tegra-Ch03-MemoryManagement]]｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch05-EGLInteroperability]]
