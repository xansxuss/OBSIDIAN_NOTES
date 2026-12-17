---
title: TensorRT 10.5.0 Performance - 進階效能量測技術
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/measurement-techniques.html
author:
published:
created: 2026-11-20
description: TensorRT 推論效能量測方法：Wall-Clock 計時、CUDA Events、內建 Profiler、Nsight 工具、DLA 分析與記憶體追蹤。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - 效能分析
  - CUDA
  - Nsight
  - Profiling
  - DLA
---

# TensorRT 進階效能量測技術

## 核心量測指標

| 指標 | 說明 | 目標 |
|------|------|------|
| **延遲（Latency）** | 單次推論從輸入到輸出的耗時 | 越低越好；即時/安全應用尤關鍵 |
| **吞吐量（Throughput）** | 固定時間內完成的推論次數 | 越高越好；代表運算資源利用率 |
| **品質服務（QoS）** | 固定最大延遲下的吞吐量 | 兼顧使用者體驗與系統效率 |

> 量測範圍建議只涵蓋**網路推論本身**，不含前後處理（前後處理依應用差異太大）。

---

## 量測方法比較

| 方法 | 工具 / API | 特點 | 適用場景 |
|------|-----------|------|---------|
| Wall-Clock 計時 | `std::chrono::steady_clock` | 簡單；需 host/device 同步 | 整體延遲概覽 |
| CUDA Events | `cudaEvent_t` | GPU 側時間戳，避免同步噪音 | 重疊推論、精確 GPU 計時 |
| 內建 TensorRT Profiler | `IProfiler` / `setProfiler()` | 逐層計時 | 瓶頸定位、Engine 版本比較 |
| Nsight Deep Learning Designer | GUI + 命令列 | ONNX → TRT 層級對應、GPU 計數器 | ONNX 模型全面分析 |
| Nsight Systems (`nsys`) | CLI + GUI | CPU/GPU 活動時間軸、NVTX | 整體系統 timeline 分析 |

---

## 1. Wall-Clock 計時

推論為非同步操作，**必須加 `cudaStreamSynchronize`** 才能正確計算耗時。

```cpp
#include <chrono>

auto startTime = std::chrono::steady_clock::now();
context->enqueueV3(stream);
cudaStreamSynchronize(stream);
auto endTime = std::chrono::steady_clock::now();
float totalTime = std::chrono::duration<float, std::milli>(endTime - startTime).count();
```

---

## 2. CUDA Events 計時

避免 host/device 同步開銷，適合多推論並行場景。

```cpp
cudaEvent_t start, end;
cudaEventCreate(&start);
cudaEventCreate(&end);

cudaEventRecord(start, stream);
context->enqueueV3(stream);
cudaEventRecord(end, stream);

cudaEventSynchronize(end);
float totalTime;
cudaEventElapsedTime(&totalTime, start, end);
```

---

## 3. 內建 TensorRT Profiler

實作 `IProfiler` 介面後，呼叫 `IExecutionContext::setProfiler()` 啟用；推論完成後 Profiler 物件會收到每層計時資訊。

**注意事項：**
- Loop 內的層會被編譯成單一 monolithic 層，無法單獨計時
- 部分 Transformer 子圖（新一代圖最佳化器處理）不支援 Profiler API，需改用 CUDA Profiling 工具
- 範例可參考 TensorRT 範例程式碼 `common.h`

---

## 4. Nsight Deep Learning Designer

基於 TensorRT 的 ONNX 整合分析環境，可將 TRT 層與原始 ONNX 算子對應。

### 主要設定分頁

| 分頁 | 設定內容 |
|------|---------|
| Common | ONNX 模型路徑、已建 TRT Engine、報告儲存位置 |
| Tactics | 型別模式（預設/型別約束/強型別）、FP16/BF16/TF32/INT8/FP8 開關 |
| Optimizer | Refittable weights、INT8 量化 calibration cache |
| Profiler | 鎖定 GPU 時脈、GPU 計數器採樣率 |

### Timeline / Layer Table 功能

- **Timeline View**：每條推論 stream 顯示為一排，藍色高亮為 Tensor 記憶體複製或重排格式的 overhead
- **Network Metrics Table**：顯示所有 TRT 層的類型、維度、精度、推論時間（絕對值與百分比）；可依名稱篩選，點擊超連結可跳回 ONNX 原始節點
- **Dynamic Shapes**：分析前需指定 optimization profile（可在 Optimizer 分頁設定 `Inferred Batch`）

---

## 5. Nsight Systems（nsys）

### 標準 trtexec 分析流程

```bash
# Step 1：建立並序列化 Engine（排除 build phase 雜訊）
trtexec --onnx=foo.onnx --profilingVerbosity=detailed --saveEngine=foo.plan

# Step 2：僅分析推論階段
nsys profile -o foo_profile --capture-range cudaProfilerApi \
  trtexec --profilingVerbosity=detailed --loadEngine=foo.plan \
          --warmUp=0 --duration=0 --iterations=50
```

| 旗標 | 說明 |
|------|------|
| `--profilingVerbosity=detailed` | 在 NVTX 標記中顯示層輸入輸出維度、算子、參數、tactic 編號 |
| `--warmUp=0 --duration=0 --iterations=50` | 控制推論次數，避免 nsys-rep 過大 |
| `--cuda-graph-trace=node` | 啟用 CUDA Graph 時，查看每個 kernel 的執行資訊 |
| `--gpu-metrics-device all` | 採樣 GPU 時脈、DRAM 頻寬、Tensor Core 使用率（僅 discrete GPU） |

> **原則**：先 build + serialize，再 load 分析；若無法分兩階段，可用 `cudaProfilerStart()` / `cudaProfilerStop()` + `-c cudaProfilerApi` 限定分析範圍。

### NVTX 追蹤控制

啟用詳細 NVTX 標記（`ProfilingVerbosity::kDETAILED`）可看到層的完整資訊，但**會增加 `enqueueV3()` 的延遲**，影響效能量測結果。

```cpp
// 停用 NVTX
builderConfig->setProfilingVerbosity(ProfilingVerbosity::kNONE);

// 啟用詳細資訊（含輸入輸出維度、tactic 編號等）
builderConfig->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);
```

---

## 6. DLA 分析（Jetson 平台）

```bash
nsys profile -t cuda,nvtx,nvmedia,osrt \
  --accelerator-trace=nvmedia --show-output=true \
  trtexec --loadEngine=alexnet_int8.plan \
          --warmUp=0 --duration=0 --iterations=20
```

| 觀察重點 | 說明 |
|---------|------|
| `NvMediaDLASubmit` | 每個 DLA 子圖提交一次任務 |
| DLA timeline | 任務執行時間顯示於 "Other accelerators trace" |
| GPU Fallback kernels | `permutationKernelPLC3`、`copyPackedKernel` 為資料重排格式用 |
| EGLStream | GPU ↔ DLA 記憶體傳輸通道 |

---

## 7. 記憶體追蹤

建議實作自訂 `IGpuAllocator`（搭配 `cudaMalloc` / `cudaFree`），記錄每次分配的時間戳與大小，可隨時間追蹤 device 記憶體用量。

- **IBuilder**（build 階段）與 **IRuntime**（deserialize 階段）均支援設定自訂 allocator
- 行動裝置（如 Jetson Nano）GPU/CPU 共用系統記憶體，大型網路可能需擴充 swap：

```bash
if [ ! -e /swapfile ]; then
    sudo fallocate -l 4G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo /bin/sh -c 'echo "/swapfile \t none \t swap \t defaults \t 0 \t 0" >> /etc/fstab'
    sudo swapon -a
fi
```

---

## 相關筆記

- [[TRT1050-PF-Ch01-Benchmarking]] — trtexec 基準測試
- [[TRT1050-PF-Ch03-HWSWEnvironment]] — 硬體/軟體環境對效能的影響
- [[TRT1050-IL-Ch21-WorkWithDLA]] — DLA 完整使用說明
